package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ---------------------------------------------------------------------------
// Config: всё настраивается из JSON-файла (пути, бинарь, таймаут и список
// моделей). Модель — это имя, алиасы (значения поля "model" в запросе),
// переменные окружения и argv llama-server.
// ---------------------------------------------------------------------------

type ModelDef struct {
	Name    string            `json:"name"`
	Aliases []string          `json:"aliases"`
	Env     map[string]string `json:"env"`
	Args    []string          `json:"args"`
	Bin     string            `json:"bin"` // опц.: бинарник этой модели (переопределяет глобальный llama_bin)
}

// bin возвращает бинарник модели: свой, если задан, иначе глобальный llama_bin.
func (m *ModelDef) bin(c *Config) string {
	if b := strings.TrimSpace(m.Bin); b != "" {
		return b
	}
	return c.LlamaBin
}

func (m *ModelDef) allNames() []string {
	out := []string{m.Name}
	for _, a := range m.Aliases {
		a = strings.TrimSpace(a)
		if a != "" && a != m.Name {
			out = append(out, a)
		}
	}
	return out
}

type Config struct {
	ListenAddr   string `json:"listen_addr"`
	BackendAddr  string `json:"backend_addr"`
	LlamaBin     string `json:"llama_bin"`
	Cwd          string `json:"cwd"`
	LoadTimeout  string `json:"load_timeout"`
	DefaultModel string `json:"default_model"` // модель для старта: не задано -> первая в списке, "none" -> не грузить
	NvidiaSmi    string `json:"nvidia_smi"`    // дашборд: путь к nvidia-smi ("" -> из PATH, "none" -> не опрашивать GPU)
	BackendUI    string `json:"backend_ui"`    // дашборд: ссылка на web-UI llama-server ("" -> http://<хост>:<порт backend_addr>/)
	// дашборд: оценка мощности от розетки = (GPU + CPU + DRAM + power_base_watts) / psu_efficiency
	PowerBaseWatts      *float64        `json:"power_base_watts"` // плата, диски, вентиляторы и т.п. (по умолчанию 50)
	PSUEfficiency       float64         `json:"psu_efficiency"`   // КПД блока питания, 0..1 (по умолчанию 0.9)
	Scheduler           SchedulerConfig `json:"scheduler"`
	FailureCooldown     string          `json:"failure_cooldown"`
	HistoryRetention    string          `json:"history_retention"`
	ElectricityPrice    float64         `json:"electricity_price"`
	cooldown, retention time.Duration
	Models              []*ModelDef `json:"models"`

	// resolved
	table map[string]*ModelDef
	order []*ModelDef
	loadT time.Duration
}

func loadConfig(path string) (*Config, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read config: %w", err)
	}
	var c Config
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("parse config %s: %w", path, err)
	}
	if dec.Decode(new(any)) != io.EOF {
		return nil, fmt.Errorf("config %s: unexpected data after JSON object", path)
	}
	// default-значения
	if c.ListenAddr == "" {
		c.ListenAddr = ":8080"
	}
	if c.BackendAddr == "" {
		c.BackendAddr = "127.0.0.1:8081"
	}
	if c.LlamaBin == "" {
		c.LlamaBin = "./llama.cpp/build/bin/llama-server"
	}
	if c.Cwd == "" {
		c.Cwd = "."
	}
	if c.LoadTimeout == "" {
		c.LoadTimeout = "15m"
	}
	c.loadT, err = time.ParseDuration(c.LoadTimeout)
	if err != nil {
		return nil, fmt.Errorf("parse load_timeout %q: %w", c.LoadTimeout, err)
	}
	if c.loadT <= 0 {
		return nil, errors.New("load_timeout must be positive")
	}
	if err := c.defaults(); err != nil {
		return nil, err
	}
	if len(c.Models) == 0 {
		return nil, fmt.Errorf("config %s: no models defined", path)
	}
	if err := c.buildTable(); err != nil {
		return nil, err
	}
	return &c, nil
}

// buildTable строит (или перестраивает) таблицу алиасов для моделей.
func (c *Config) buildTable() error {
	c.table = make(map[string]*ModelDef, len(c.Models)*2)
	c.order = c.order[:0]
	seen := map[string]string{} // alias -> model name (для контроля дублей)
	for i, m := range c.Models {
		if m == nil {
			return fmt.Errorf("config: models[%d] must not be null", i)
		}
		if m.Name == "" {
			return fmt.Errorf("config: model has empty name")
		}
		for _, n := range m.allNames() {
			key := strings.ToLower(n)
			if owner, dup := seen[key]; dup {
				return fmt.Errorf("config: alias %q is used by both %q and %q", n, owner, m.Name)
			}
			seen[key] = m.Name
			c.table[key] = m
		}
		c.order = append(c.order, m)
	}
	d := strings.TrimSpace(c.DefaultModel)
	if d != "" && !strings.EqualFold(d, "none") {
		if _, ok := c.table[strings.ToLower(d)]; !ok {
			return fmt.Errorf("config: default_model %q not found", c.DefaultModel)
		}
	}
	return nil
}

// startupModel возвращает модель, которую прокси грузит при старте:
// default_model, если задан; иначе первая модель из списка;
// "none" (регистр не важен) — автозагрузки нет вообще.
func (c *Config) startupModel() *ModelDef {
	d := strings.TrimSpace(c.DefaultModel)
	if strings.EqualFold(d, "none") {
		return nil
	}
	if d != "" {
		return c.resolve(d)
	}
	return c.order[0]
}

func (c *Config) resolve(name string) *ModelDef {
	return c.table[strings.ToLower(strings.TrimSpace(name))]
}

func (c *Config) knownNames() string {
	var out []string
	for _, m := range c.order {
		out = append(out, m.Name)
	}
	return strings.Join(out, ", ")
}

// backendArgs = argv модели, где любой --port/<value> из конфига заменён
// нашим (порт берётся из backend_addr).
func backendArgs(m *ModelDef, port string) []string {
	args := make([]string, 0, len(m.Args)+2)
	for i := 0; i < len(m.Args); i++ {
		if m.Args[i] == "--port" || m.Args[i] == "-port" {
			i++ // заодно выкидываем значение порта
			continue
		}
		args = append(args, m.Args[i])
	}
	args = append(args, "--port", port)
	return args
}

func (c *Config) backendPort() string {
	_, port, _ := net.SplitHostPort(c.BackendAddr)
	return port
}

// ---------------------------------------------------------------------------
// running = процесс бэкенда, поднятый прокси.
// ---------------------------------------------------------------------------

type running struct {
	cmd  *exec.Cmd
	done chan struct{}
	ctx  context.Context
}

// server — HTTP-прокси, притворяющийся llama-server. Держит ровно один
// реальный llama-server на backend-порту.
type server struct {
	cfg       *Config
	proxy     *httputil.ReverseProxy
	startTime time.Time

	mu sync.Mutex
	scheduler
	activeAddr string
	history    *history
	bench      benchmark
	current    string    // ModelDef.Name, "external" или ""
	loadedDef  *ModelDef // конфиг-модель, по которой поднят бэкенд
	backendID  string    // id модели, который сообщает сам бэкенд
	run        *running

	inflight int

	// Состояние для дашборда (под mu).
	phase       string    // "", "draining", "loading", "unloading"
	phaseTarget string    // модель, на которую идёт свитч
	phaseSince  time.Time //
	loadedAt    time.Time // когда текущая модель стала готова
	lastErr     string
	lastErrAt   time.Time
	adminBusy   bool // идёт свитч/выгрузка, запущенные с дашборда

	mon  *monitor
	logs *logTail
	reqs *reqLog
}

var (
	configFlag = flag.String("config", "config.json", "path to the JSON config file")
	checkFlag  = flag.Bool("check", false, "validate the config and print resolved models, then exit")
)

// ---------------------------------------------------------------------------
// Управление бэкендом.
// ---------------------------------------------------------------------------

// cfgSnapshot атомарно снимает ссылку на текущий конфиг (для SIGHUP-reload).
func (s *server) cfgSnapshot() *Config {
	s.mu.Lock()
	c := s.cfg
	s.mu.Unlock()
	return c
}

func (s *server) stopCurrent() {
	s.mu.Lock()
	cr := s.run
	s.run = nil
	s.current = ""
	s.activeAddr = ""
	if s.loadedDef != nil && time.Since(s.loadedAt) >= time.Minute {
		delete(s.failures, s.loadedDef)
	}
	s.loadedDef = nil
	s.backendID = ""
	s.loadedAt = time.Time{}
	s.mu.Unlock()

	if cr == nil {
		return
	}
	// SIGINT — это то же самое, что Ctrl+C в терминале: llama-server
	// корректно завершается сам (чистит память/GPU, пишет лог выхода).
	log.Printf("stopping backend: pid=%d (SIGINT, grace 15s)", cr.cmd.Process.Pid)
	_ = cr.cmd.Process.Signal(os.Interrupt)
	select {
	case <-cr.done:
	case <-time.After(15 * time.Second):
		log.Printf("backend pid=%d did not exit in 15s, sending SIGKILL", cr.cmd.Process.Pid)
		_ = cr.cmd.Process.Kill()
		<-cr.done
	}
	log.Printf("backend stopped")
}

func (s *server) start(c *Config, m *ModelDef) (*running, error) {
	env := make([]string, 0, len(os.Environ())+len(m.Env))
	managed := make(map[string]bool, len(m.Env))
	for k := range m.Env {
		managed[k] = true
	}
	for _, e := range os.Environ() {
		var k string
		if i := strings.IndexByte(e, '='); i > 0 {
			k = e[:i]
		}
		if managed[k] {
			continue
		}
		env = append(env, e)
	}
	for k, v := range m.Env {
		env = append(env, k+"="+v)
	}

	args := backendArgs(m, c.backendPort())

	bin, _ := filepath.Abs(m.bin(c))
	cwd, _ := filepath.Abs(c.Cwd)

	log.Printf("starting %s: %s %s (cwd=%s)", m.Name, bin, strings.Join(args, " "), cwd)
	rc := exec.Command(bin, args...)
	rc.Dir = cwd
	rc.Env = env
	rc.Stdout = os.Stdout
	rc.Stderr = os.Stderr
	if s.logs != nil {
		// Хвост лога + скорость последнего запроса для дашборда.
		rc.Stdout = io.MultiWriter(os.Stdout, s.logs)
		rc.Stderr = io.MultiWriter(os.Stderr, s.logs)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closing {
		return nil, errors.New("proxy stopping")
	}
	if err := rc.Start(); err != nil {
		return nil, fmt.Errorf("start backend: %w", err)
	}

	done := make(chan struct{})
	ctx, cancel := context.WithCancel(context.Background())
	cr := &running{cmd: rc, done: done, ctx: ctx}
	s.run = cr

	go func() {
		waitErr := rc.Wait()
		cancel()
		close(done)
		s.mu.Lock()
		isCurrent := s.run != nil && s.run.cmd == rc
		code := -1
		if rc.ProcessState != nil {
			code = rc.ProcessState.ExitCode()
		}
		if isCurrent {
			if s.loadedDef == m {
				if time.Since(s.loadedAt) >= time.Minute {
					delete(s.failures, m)
				}
				s.recordFailureLocked(m, true)
			}
			s.loadedDef = nil
			s.run = nil
			s.current = ""
			s.activeAddr = ""
			s.backendID = ""
			s.loadedAt = time.Time{}
			s.lastErr = fmt.Sprintf("llama-server (%s) завершился сам: code=%d", m.Name, code)
			s.lastErrAt = time.Now()
		}
		s.mu.Unlock()
		if isCurrent {
			log.Printf("backend (%s) exited: code=%d err=%v", m.Name, code, waitErr)
		}
	}()
	return cr, nil
}

// Следим за конкретным процессом даже после очистки s.run в Wait.
func waitReady(c *Config, cr *running) (string, error) {
	ctx, cancel := context.WithTimeout(cr.ctx, c.loadT)
	defer cancel()
	client := &http.Client{Timeout: 3 * time.Second}
	for {
		req, err := http.NewRequestWithContext(ctx, "GET", "http://"+c.BackendAddr+"/v1/models", nil)
		if err != nil {
			return "", err
		}
		if resp, err := client.Do(req); err == nil {
			var doc struct{ Data []struct{ ID string } }
			err = json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&doc)
			resp.Body.Close()
			if resp.StatusCode == 200 && err == nil && len(doc.Data) > 0 && doc.Data[0].ID != "" {
				return doc.Data[0].ID, nil
			}
		}
		select {
		case <-ctx.Done():
			if cr.ctx.Err() != nil {
				return "", errors.New("backend exited during model load")
			}
			return "", fmt.Errorf("timed out after %s waiting for backend", c.loadT)
		case <-time.After(500 * time.Millisecond):
		}
	}
}

// loadedIs возвращает реальный id модели и загрузлена ли модель m
// (сравнение по указателю: после SIGHUP модель с изменёнными
// параметрами получит новый указатель и будет переподнята).
func (s *server) loadedIs(m *ModelDef) (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.current == m.Name && s.loadedDef == m {
		return s.backendID, true
	}
	return "", false
}

// Публикуем только полностью проверенный неизменяемый снимок.
func (s *server) reload(path string) error {
	c, err := loadConfig(path)
	if err != nil {
		return err
	}
	s.mu.Lock()
	old := s.cfg
	// Модели без изменений оставляем теми же указателями: тогда уже
	// загруженная модель после обычного reload переподниматься не будет.
	for i, m := range c.Models {
		for _, o := range old.Models {
			if old.BackendAddr == c.BackendAddr && old.Cwd == c.Cwd && o.bin(old) == m.bin(c) && reflect.DeepEqual(*o, *m) {
				c.Models[i] = o
				break
			}
		}
	}
	if err := c.buildTable(); err != nil {
		s.mu.Unlock()
		return err
	}
	s.cfg = c
	for m := range s.failures {
		if c.resolve(m.Name) != m {
			delete(s.failures, m)
		}
	}
	s.dispatchLocked(false)
	s.mu.Unlock()
	s.history.setRetention(c.retention)
	s.pruneHistory(false)
	log.Printf("config reloaded from %s: %d model(s): %s", path, len(c.Models), c.knownNames())
	return nil
}

// ---------------------------------------------------------------------------
// HTTP-обработка.
// ---------------------------------------------------------------------------

func rewriteModelField(body []byte, id string) []byte {
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(body, &doc); err != nil {
		return body
	}
	raw, err := json.Marshal(id)
	if err != nil {
		return body
	}
	doc["model"] = raw
	out, err := json.Marshal(doc)
	if err != nil {
		return body
	}
	return out
}

func looksLikeJSON(b []byte) bool {
	for _, c := range b {
		switch c {
		case ' ', '\t', '\r', '\n':
			continue
		case '{':
			return true
		}
		return false
	}
	return false
}

func aiError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    "server_error",
			"code":    strconv.Itoa(code),
		},
	})
}

func (s *server) writeModels(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	c := s.cfgSnapshot()
	data := make([]map[string]string, 0, len(c.order))
	for _, m := range c.order {
		data = append(data, map[string]string{
			"id": m.Name, "object": "model", "owned_by": "llama-proxy",
		})
	}
	_ = json.NewEncoder(w).Encode(map[string]any{"object": "list", "data": data})
}

func (s *server) writeStatus(w http.ResponseWriter) {
	s.mu.Lock()
	cur := s.current
	pid := 0
	if s.run != nil && s.run.cmd.Process != nil {
		pid = s.run.cmd.Process.Pid
	}
	s.mu.Unlock()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"current":     cur,
		"backend_pid": pid,
		"up_seconds":  int(time.Since(s.startTime).Seconds()),
	})
}

func (s *server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	c := s.cfgSnapshot()
	switch r.URL.Path {
	case "/":
		if r.Method == http.MethodGet || r.Method == http.MethodHead {
			s.serveDashboard(w, r)
			return
		}
		_, _ = io.WriteString(w, "llama-proxy ok\n")
		return
	case "/health":
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, "llama-proxy ok\n")
		return
	case "/_admin/status":
		s.writeStatus(w)
		return
	case "/v1/models", "/models":
		if r.Method == http.MethodGet {
			s.writeModels(w)
			return
		}
	}
	if strings.HasPrefix(r.URL.Path, "/_admin/api/") {
		s.serveAdminAPI(w, r)
		return
	}

	// Журнал запросов для дашборда (статус, длительность, ожидание).
	sw := &statusWriter{ResponseWriter: w}
	w = sw
	var entry *reqEntry
	if s.reqs != nil && logRequest(r) {
		client := logLabel(r.Header.Get("X-Client-Name"))
		if client == "" {
			client = logLabel(r.UserAgent())
		}
		entry = s.reqs.begin(r.Method, r.URL.Path, client)
		if entry != nil {
			sw.firstData = func() {
				s.reqs.update(entry, func(e *reqEntry) {
					ms := time.Now().UnixMilli() - e.Start
					e.FirstDataMs, e.Phase = &ms, "responding"
				})
			}
		}
		defer func() {
			s.reqs.end(entry, sw.status, sw.n)
			if entry != nil {
				s.history.request(*entry)
			}
		}()
	}

	var body []byte
	if r.Body != nil {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			aiError(w, http.StatusBadRequest, "failed to read request body: "+err.Error())
			return
		}
		body = b
	}

	var m *ModelDef
	unknownModel := ""
	if len(body) > 0 && looksLikeJSON(body) {
		var doc map[string]json.RawMessage
		if json.Unmarshal(body, &doc) == nil {
			if raw, ok := doc["model"]; ok {
				var name string
				if json.Unmarshal(raw, &name) == nil {
					if strings.TrimSpace(name) != "" {
						m = c.resolve(name)
						if m == nil {
							unknownModel = name
						}
					}
				}
			}
		}
	}

	var route admission
	switch {
	case m != nil:
		t0 := time.Now()
		s.reqs.update(entry, func(e *reqEntry) { e.Model, e.Phase, e.waitStart = m.Name, "waiting", t0 })
		var ticketID uint64
		if entry != nil {
			ticketID = entry.ID
		}
		var err error
		route, err = s.acquire(r.Context(), m.Name, ticketID, true)
		s.reqs.update(entry, func(e *reqEntry) { e.WaitMs, e.Phase = time.Since(t0).Milliseconds(), "routing" })
		if err != nil {
			// Клиент отвалился, пока запрос стоял в очереди:
			// отвечать неоткуда и некому.
			if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
				sw.status = 499
				return
			}
			code := http.StatusServiceUnavailable
			if errors.Is(err, errFull) {
				code = http.StatusTooManyRequests
			}
			if errors.Is(err, errRemoved) {
				code = http.StatusConflict
			}
			var retry *blockedError
			if errors.As(err, &retry) {
				w.Header().Set("Retry-After", strconv.Itoa(retry.seconds))
			}
			aiError(w, code, "model switch failed: "+err.Error())
			return
		}
		if route.id != "" {
			body = rewriteModelField(body, route.id)
		}
	case unknownModel != "":
		s.reqs.update(entry, func(e *reqEntry) { e.Model = logLabel(unknownModel) })
		aiError(w, http.StatusNotFound, "unknown model "+strconv.Quote(unknownModel)+", available: "+c.knownNames())
		return
	default:
		s.mu.Lock()
		if s.current == "" || s.phase != "" || s.closing {
			s.mu.Unlock()
			aiError(w, 503, "no model loaded or switching, specify \"model\" in the request (available: "+c.knownNames()+")")
			return
		}
		route = s.admitLocked(true)
		s.mu.Unlock()
	}
	defer s.release()
	r = r.WithContext(context.WithValue(r.Context(), backendKey{}, route.addr))
	r.Body = io.NopCloser(bytes.NewReader(body))
	r.ContentLength = int64(len(body))
	r.Header.Del("Content-Length")
	r.Header.Del("Transfer-Encoding")

	fwdModel := route.model
	s.reqs.update(entry, func(e *reqEntry) { e.Model, e.Phase = fwdModel, "forwarded" })
	log.Printf("%s %s -> backend (model=%s)", r.Method, r.URL.RequestURI(), fwdModel)
	if entry != nil && r.Method == http.MethodPost {
		switch strings.TrimSuffix(r.URL.Path, "/") {
		case "/v1/chat/completions", "/v1/completions", "/completion", "/v1/responses", "/v1/messages":
			s.history.activity(1, 0, 0)
			generating := false
			defer func() {
				stats := sw.observer.finish()
				s.reqs.update(entry, func(e *reqEntry) { e.inferenceStats = stats })
				if generating {
					s.history.activity(0, -1, 0)
				} else {
					s.history.activity(-1, 0, 0)
				}
			}()
			sw.observer = &responseObserver{start: time.UnixMilli(entry.Start), onToken: func(ms int64) {
				generating = true
				s.history.activity(-1, 1, 0)
				s.reqs.update(entry, func(e *reqEntry) { e.TTFT = &ms })
			}}
		}
	}
	s.proxy.ServeHTTP(w, r)
}

func newProxy() *httputil.ReverseProxy {
	return &httputil.ReverseProxy{
		FlushInterval: -1,
		Director: func(req *http.Request) {
			backend := req.Context().Value(backendKey{}).(string)
			req.URL.Scheme = "http"
			req.URL.Host = backend
			req.Host = backend
		},
		Transport: &http.Transport{
			MaxIdleConns:        64,
			MaxIdleConnsPerHost: 64,
			IdleConnTimeout:     90 * time.Second,
			DisableCompression:  true,
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			log.Printf("proxy error %s %s: %v", r.Method, r.URL.Path, err)
			aiError(w, http.StatusBadGateway, "backend error: "+err.Error())
		},
	}
}

func (s *server) adoptExisting() {
	client := &http.Client{Timeout: 2 * time.Second}
	addr := s.cfgSnapshot().BackendAddr
	resp, err := client.Get("http://" + addr + "/v1/models")
	if err != nil {
		return
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return
	}
	var doc struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	_ = json.Unmarshal(body, &doc)
	id := ""
	if len(doc.Data) > 0 {
		id = doc.Data[0].ID
	}
	s.mu.Lock()
	if s.cfg.BackendAddr != addr || s.closing {
		s.mu.Unlock()
		return
	}
	s.current = "external"
	s.activeAddr = addr
	s.backendID = id
	s.mu.Unlock()
	log.Printf("WARNING: llama-server already running at %s (model %q). Proxy will adopt it, but cannot kill it on switch — stop that process manually if a switch fails.", s.cfgSnapshot().BackendAddr, id)
}

func printResolved(c *Config) {
	for _, m := range c.order {
		fmt.Printf("model %q (aliases: %s)\n", m.Name, strings.Join(m.allNames(), ", "))
		fmt.Printf("  bin : %s\n", m.bin(c))
		fmt.Printf("  env : %v\n", m.Env)
		fmt.Printf("  args: %s\n", strings.Join(m.Args, " "))
	}
	if dm := c.startupModel(); dm != nil {
		fmt.Printf("startup model: %s\n", dm.Name)
	} else {
		fmt.Println("startup model: none (auto-load disabled)")
	}
}

func main() {
	flag.Parse()
	log.SetPrefix("llama-proxy: ")
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)

	c, err := loadConfig(*configFlag)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("loaded config %s: %d model(s), backend %s, timeout %s",
		*configFlag, len(c.Models), c.BackendAddr, c.loadT)

	if *checkFlag {
		printResolved(c)
		return
	}

	s := &server{cfg: c, startTime: time.Now(), reqs: newReqLog()}
	s.logs = newLogTail(func() string {
		s.mu.Lock()
		defer s.mu.Unlock()
		return s.current
	})
	s.mon = newMonitor(s)
	s.proxy = newProxy()
	s.history = newHistory(time.Now(), c.retention)
	listener, err := net.Listen("tcp", c.ListenAddr)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("proxy listening on %s", listener.Addr())
	srv := &http.Server{
		Addr:              c.ListenAddr,
		Handler:           s,
		ReadHeaderTimeout: 30 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, notifySignals()...)
	s.startBackground()
	go func() {
		for sgn := range sig {
			if isReload(sgn) {
				if err := s.reload(*configFlag); err != nil {
					log.Printf("config reload failed, keeping old config: %v", err)
				}
				continue
			}
			log.Printf("signal %v received, shutting down", sgn)
			s.shutdownBackend()
			os.Exit(0)
		}
	}()

	if err := srv.Serve(listener); err != nil && err != http.ErrServerClosed {
		log.Fatal(err)
	}
}

package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

func testConfig(t *testing.T, fields string) *Config {
	t.Helper()
	c, err := loadConfig(writeTmpConfig(t, `{`+fields+`"models":[{"name":"a"},{"name":"b"},{"name":"c"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func waitFor(t *testing.T, check func() bool) {
	t.Helper()
	deadline := time.Now().Add(4 * time.Second)
	for !check() {
		if time.Now().After(deadline) {
			t.Fatal("condition timed out")
		}
		time.Sleep(time.Millisecond)
	}
}

func TestQueueGroupsLimitsAndCancellation(t *testing.T) {
	c := testConfig(t, `"scheduler":{"max_batch_size":1,"max_queue_size":3},`)
	s := &server{cfg: c, current: "a", loadedDef: c.Models[0], inflight: 1}
	enqueue := func(ctx context.Context, id uint64, model string, n int) chan error {
		ch := make(chan error, 1)
		go func() { _, err := s.acquire(ctx, model, id, true); ch <- err }()
		waitFor(t, func() bool { return s.proxySnapshot(c).Queued == n })
		return ch
	}
	first := enqueue(context.Background(), 1, "b", 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	second := enqueue(ctx, 2, "c", 2)
	if _, err := s.acquire(context.Background(), "a", 3, true); err != nil {
		t.Fatal(err)
	}
	third := enqueue(context.Background(), 4, "a", 3)
	if _, err := s.acquire(context.Background(), "c", 5, true); !errors.Is(err, errFull) {
		t.Fatal("queue limit", err)
	}
	if !s.manageQueue(2, false) || s.proxySnapshot(c).PhaseTarget != "c" {
		t.Fatal("priority ignored")
	}
	cancel()
	select {
	case err := <-second:
		if !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
	case <-time.After(time.Second):
		t.Fatal("cancellation stuck behind first request")
	}
	if !s.manageQueue(1, true) || !errors.Is(<-first, errRemoved) {
		t.Fatal("manual cancel")
	}
	if err := <-third; err != nil {
		t.Fatal(err)
	}
	if p := s.proxySnapshot(c); p.Inflight != 3 || p.Queued != 0 || p.Phase != "" {
		t.Fatalf("%+v", p)
	}
}

func TestQueueFairness(t *testing.T) {
	for _, mode := range []string{"fifo", "group_by_model"} {
		c := testConfig(t, fmt.Sprintf(`"scheduler":{"strategy":%q,"max_wait":"1s"},`, mode))
		s := &server{cfg: c, current: "a", loadedDef: c.Models[0], inflight: 1}
		for _, name := range []string{"b", "a"} {
			s.pending = append(s.pending, &ticket{ctx: context.Background(), name: name, count: true, at: time.Now(), reply: make(chan admission, 1)})
		}
		if mode != "fifo" {
			s.pending[0].at = time.Now().Add(-2 * time.Second)
		}
		s.dispatchLocked(false)
		if s.phaseTarget != "b" || len(s.pending) != 2 {
			t.Fatalf("%s: overtook oldest request", mode)
		}
	}
}

func TestExitAndCooldown(t *testing.T) {
	c := testConfig(t, `"llama_bin":"/usr/bin/false","backend_addr":"127.0.0.1:1","load_timeout":"1m",`)
	s := &server{cfg: c}
	for range 3 {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		_, err := s.acquire(ctx, "a", 1, true)
		cancel()
		if err == nil || !strings.Contains(err.Error(), "exited") {
			t.Fatalf("expected early exit, got %v", err)
		}
	}
	w := httptest.NewRecorder()
	s.ServeHTTP(w, httptest.NewRequest("POST", "/completion", strings.NewReader(`{"model":"a"}`)))
	if w.Code != 503 || w.Header().Get("Retry-After") == "" || s.proxySnapshot(c).Paused["a"] <= 0 {
		t.Fatal(w.Code, w.Body.String())
	}
	if s.blockedLocked(c.Models[1]) != nil {
		t.Fatal("blocked another model")
	}
	s.failures[c.Models[0]] = failure{count: 3, until: time.Now().Add(-time.Second)}
	if s.blockedLocked(c.Models[0]) != nil {
		t.Fatal("pause did not expire")
	}
}

func TestReloadImmutableAndPinned(t *testing.T) {
	old := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "original") }))
	defer old.Close()
	c := testConfig(t, fmt.Sprintf(`"backend_addr":%q,`, strings.TrimPrefix(old.URL, "http://")))
	s := &server{cfg: c, current: "a", loadedDef: c.Models[0], activeAddr: c.BackendAddr}
	s.proxy = newProxy()
	path := writeTmpConfig(t, fmt.Sprintf(`{"backend_addr":%q,"models":[{"name":"a"}]}`, c.BackendAddr))
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for range 10000 {
			_ = c.knownNames()
			_ = describeModel(c.Models[0])
		}
	}()
	for range 5 {
		if err := s.reload(path); err != nil {
			t.Fatal(err)
		}
	}
	wg.Wait()
	if s.cfg.resolve("a") != c.Models[0] {
		t.Fatal("unexpected restart")
	}
	if err := s.reload(writeTmpConfig(t, `{"models":[null]}`)); err == nil {
		t.Fatal("null model accepted")
	}
	if err := s.reload(writeTmpConfig(t, `{"backend_addr":"[::1]:8123","models":[{"name":"a"}]}`)); err != nil {
		t.Fatal(err)
	}
	if s.cfg.backendPort() != "8123" || s.cfg.resolve("a") == c.Models[0] {
		t.Fatal("must restart on new port")
	}
	w := httptest.NewRecorder()
	s.ServeHTTP(w, httptest.NewRequest("GET", "/props", nil))
	if w.Body.String() != "original" {
		t.Fatal("existing process lost its address", w.Body)
	}
}

func TestDashboardDuringStartup(t *testing.T) {
	c := testConfig(t, `"nvidia_smi":"none","backend_addr":"127.0.0.1:1",`)
	s := &server{cfg: c, history: newHistory(time.Now(), c.retention), reqs: newReqLog()}
	s.mon = newMonitor(s)
	// Настоящий процесс ждёт готовности, пока дашборд обслуживает запросы.
	c.LlamaBin = "/bin/sh"
	c.Models[0].Args = []string{"-c", "exec sleep 20"}
	s.startBackground()
	defer s.shutdownBackend()
	waitFor(t, func() bool { return s.proxySnapshot(c).PID != 0 })
	for _, path := range []string{"/", "/health", "/_admin/api/stats"} {
		w := httptest.NewRecorder()
		s.ServeHTTP(w, httptest.NewRequest("GET", path, nil))
		if w.Code != 200 || strings.HasSuffix(path, "stats") && !strings.Contains(w.Body.String(), `"phase":"loading"`) {
			t.Fatal(path, w.Code, w.Body)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	ch := make(chan error, 1)
	go func() { _, err := s.acquire(ctx, "b", 5, true); ch <- err }()
	waitFor(t, func() bool { return s.proxySnapshot(c).Queued == 1 })
	cancel()
	select {
	case <-ch:
	case <-time.After(time.Second):
		t.Fatal("cancel blocked by load")
	}
}

func TestReloadOccupiedPort(t *testing.T) {
	old := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "original") }))
	defer old.Close()
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { t.Error("wrong backend received HTTP request") }))
	defer other.Close()
	c := testConfig(t, fmt.Sprintf(`"backend_addr":%q,`, strings.TrimPrefix(old.URL, "http://")))
	s := &server{cfg: c, current: "a", loadedDef: c.Models[0], activeAddr: c.BackendAddr, proxy: newProxy()}
	if err := s.reload(writeTmpConfig(t, fmt.Sprintf(`{"backend_addr":%q,"models":[{"name":"a"}]}`, strings.TrimPrefix(other.URL, "http://")))); err != nil {
		t.Fatal(err)
	}
	w := httptest.NewRecorder()
	s.ServeHTTP(w, httptest.NewRequest("POST", "/completion", strings.NewReader(`{"model":"a"}`)))
	if w.Code != 503 || !strings.Contains(w.Body.String(), "already in use") {
		t.Fatal(w.Code, w.Body)
	}
	if s.current != "a" || s.activeAddr != c.BackendAddr {
		t.Fatal("lost old backend")
	}
}

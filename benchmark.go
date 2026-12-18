package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"sync"
	"time"
)

// Один и тот же набор и параметры для всех моделей. Не храним ответы.
var prompts = []string{
	"Перечисли десять крупнейших планет и спутников Солнечной системы в порядке убывания радиуса. Кратко поясни каждый пункт.",
	"Объясни на примере поиска в отсортированном массиве, как работает двоичный поиск. Приведи псевдокод и оценку сложности.",
}

type benchResult struct {
	at              time.Time
	EstimatedDecode bool `json:"estimated_decode,omitempty"`
	inferenceStats
	Model string   `json:"model"`
	Test  int      `json:"test"`
	Wall  float64  `json:"seconds"`
	Wait  float64  `json:"wait"`
	VRAM  *float64 `json:"vram_mib,omitempty"`
	Wh    *float64 `json:"wh,omitempty"`
	Error string   `json:"error,omitempty"`
}

type benchStatus struct {
	Running  bool          `json:"running"`
	Current  string        `json:"current"`
	Total    int           `json:"total"`
	Finished int64         `json:"finished"`
	Stopped  bool          `json:"stopped"`
	Results  []benchResult `json:"results"`
}

type benchmark struct {
	mu     sync.Mutex
	status benchStatus
	cancel context.CancelFunc
}

func (b *benchmark) snapshot() benchStatus {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := b.status
	out.Results = slices.Clone(out.Results)
	return out
}

func (b *benchmark) prune(cutoff time.Time, reset bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.status.Results = slices.DeleteFunc(b.status.Results, func(r benchResult) bool { return r.at.Before(cutoff) })
	if reset || !b.status.Running && b.status.Finished < cutoff.UnixMilli() {
		b.status.Results = nil
		if !b.status.Running {
			b.status = benchStatus{}
		}
	}
}

func (s *server) serveBenchmark(w http.ResponseWriter, r *http.Request, action string) {
	b := &s.bench
	if action == "benchmark/stop" {
		b.mu.Lock()
		if b.cancel != nil {
			b.cancel()
		}
		b.mu.Unlock()
		writeJSON(w, 202, map[string]bool{"ok": true})
		return
	}
	var req struct{ Models []string }
	if json.NewDecoder(r.Body).Decode(&req) != nil || len(req.Models) < 1 || len(req.Models) > 8 {
		aiError(w, 400, "выберите от 1 до 8 моделей")
		return
	}
	c := s.cfgSnapshot()
	seen := map[string]bool{}
	for i, name := range req.Models {
		m := c.resolve(name)
		if m == nil || seen[m.Name] {
			aiError(w, 400, "неизвестная или повторная модель")
			return
		}
		seen[m.Name] = true
		req.Models[i] = m.Name
	}
	b.mu.Lock()
	if b.status.Running {
		b.mu.Unlock()
		aiError(w, 409, "тест уже запущен")
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	b.cancel = cancel
	b.status = benchStatus{Running: true, Total: len(req.Models) * len(prompts)}
	b.mu.Unlock()
	go s.runBenchmark(ctx, req.Models)
	writeJSON(w, 202, map[string]bool{"ok": true})
}

func (s *server) runBenchmark(ctx context.Context, models []string) {
	b := &s.bench
	defer func() {
		b.mu.Lock()
		defer b.mu.Unlock()
		b.status.Running = false
		b.status.Current = ""
		b.status.Stopped = ctx.Err() != nil
		b.status.Finished = time.Now().UnixMilli()
		b.cancel()
		b.cancel = nil
	}()
	for _, name := range models {
		for i, prompt := range prompts {
			if ctx.Err() != nil {
				return
			}
			b.mu.Lock()
			b.status.Current = name
			b.mu.Unlock()
			result := benchResult{Model: name, Test: i + 1}
			err := s.benchOnce(ctx, prompt, &result)
			if ctx.Err() != nil {
				return
			}
			if err != nil {
				result.Error = err.Error()
			}
			b.mu.Lock()
			result.at = time.Now()
			b.status.Results = append(b.status.Results, result)
			b.mu.Unlock()
		}
	}
}

func (s *server) benchOnce(parent context.Context, prompt string, out *benchResult) error {
	ctx, cancel := context.WithTimeout(parent, s.cfgSnapshot().loadT+5*time.Minute)
	defer cancel()
	queued := time.Now()
	a, err := s.acquire(ctx, out.Model, 0, true)
	out.Wait = time.Since(queued).Seconds()
	if err != nil {
		return err
	}
	defer s.release()
	body, _ := json.Marshal(map[string]any{
		"model": a.id, "temperature": 0, "seed": 42, "max_tokens": 128, "stream": true,
		"stream_options": map[string]bool{"include_usage": true},
		"messages":       []map[string]string{{"role": "user", "content": prompt}},
	})
	req, err := http.NewRequestWithContext(ctx, "POST", "http://"+a.addr+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	client := http.Client{Timeout: 5 * time.Minute, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	var meter powerMeter
	meter.rapl.prime()
	meter.cpu = readCPUTimes()
	if s.mon != nil {
		_, out.VRAM = meter.read(s)
	}
	start := time.Now()
	prev := start
	complete := true
	wh := 0.0
	sample := func() {
		if s.mon == nil {
			complete = false
			return
		}
		watts, mem := meter.read(s)
		now := time.Now()
		if mem != nil && (out.VRAM == nil || *mem > *out.VRAM) {
			out.VRAM = mem
		}
		if watts == nil {
			complete = false
		} else {
			wh += *watts * now.Sub(prev).Hours()
		}
		prev = now
	}
	defer func() {
		out.Wall = time.Since(start).Seconds()
		// Некоторые бэкенды отдают usage без timings. Первый токен уже
		// учтён в TTFT, поэтому за оставшийся интервал пришло N−1 токенов.
		if out.Decode == nil && out.TTFT != nil && out.Output != nil && *out.Output > 1 {
			if seconds := out.Wall - float64(*out.TTFT)/1000; seconds > 0 {
				rate := float64(*out.Output-1) / seconds
				out.Decode = &rate
				out.EstimatedDecode = true
			}
		}
		sample()
		if complete {
			out.Wh = &wh
		}
	}()
	s.history.activity(1, 0, 0)
	gen := false
	defer func() {
		if gen {
			s.history.activity(0, -1, 0)
		} else {
			s.history.activity(-1, 0, 0)
		}
	}()
	observer := responseObserver{start: start, onToken: func(int64) { gen = true; s.history.activity(-1, 1, 0) }}
	res, err := client.Do(req)
	if err != nil {
		return err
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		return fmt.Errorf("HTTP %d", res.StatusCode)
	}
	buf := make([]byte, 16<<10)
	for {
		n, err := res.Body.Read(buf)
		if n > 0 {
			observer.observe(buf[:n], res.Header)
		}
		if time.Since(prev) > time.Second {
			sample()
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
	}
	out.inferenceStats = observer.finish()
	if out.TTFT == nil && out.Output == nil && out.Decode == nil {
		return errors.New("нет токенов или метрик в ответе")
	}
	return nil
}

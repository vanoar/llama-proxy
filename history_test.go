package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func adminPost(s *server, path, body string) *httptest.ResponseRecorder {
	r := httptest.NewRequest("POST", "/_admin/api/"+path, strings.NewReader(body))
	r.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	s.ServeHTTP(w, r)
	return w
}

func TestHistoryRetentionAndClear(t *testing.T) {
	c := testConfig(t, `"history_retention":"1h",`)
	now := time.Now().Truncate(time.Second)
	h := newHistory(now.Add(-time.Minute), c.retention)
	h.waiting = 2
	h.advanceLocked(now.Add(-45 * time.Second))
	h.generating = 1
	h.advanceLocked(now.Add(-15 * time.Second))
	h.changing = 1
	h.advanceLocked(now)
	h.changing, h.waiting, h.generating = 0, 0, 0
	n := 123
	e := reqEntry{Model: "a", Client: "client", Status: 200, inferenceStats: inferenceStats{Output: &n}}
	h.request(e)
	h.requests[0].at = now.Add(-2 * time.Hour)
	h.transition(now, "a", "b", nil)
	h.switches[0].At = now.Add(-2 * time.Hour).UnixMilli()
	h.request(e)
	h.transition(now, "a", "c", nil)
	r := h.report(time.Hour, 5)
	if len(r.Switches) != 1 || r.Switches[0].To != "c" || len(r.Models) != 1 || r.Models[0].Output != 123 || len(r.Clients) != 1 {
		t.Fatalf("%+v", r)
	}
	if r.Seconds[0] != 15 || r.Seconds[1] != 30 || r.Seconds[2] != 15 {
		t.Fatal(r.Seconds)
	}
	s := &server{cfg: c, history: h, reqs: newReqLog(), logs: newLogTail(nil)}
	s.reqs.end(s.reqs.begin("POST", "/x", "client"), 200, 42)
	active := s.reqs.begin("POST", "/y", "client")
	s.logs.Write([]byte("private log\n"))
	s.bench.status = benchStatus{Finished: now.UnixMilli(), Results: []benchResult{{Model: "a"}}}
	if w := adminPost(s, "clear", "{}"); w.Code != 200 {
		t.Fatal(w.Code)
	}
	lines, _ := s.logs.tail(0)
	state := s.reqs.snapshot()
	if len(lines) != 0 || state.Total != 0 || len(state.Recent) > 0 || len(state.Active) != 1 || len(s.bench.snapshot().Results) != 0 || len(h.report(time.Hour, 0).Models) != 0 {
		t.Fatal("history not cleared")
	}
	s.reqs.end(active, 200, 42)
}

func TestStreamingFirstToken(t *testing.T) {
	now := time.Now().Truncate(time.Second).Add(-time.Second)
	o := responseObserver{start: now}
	h := http.Header{"Content-Type": {"text/event-stream"}}
	o.observe([]byte("data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n:ping\n\n"), h)
	if o.stats.TTFT != nil {
		t.Fatal("counted metadata")
	}
	o.observe([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"to"), h)
	o.observe([]byte("ken\"}}]}\n\ndata: {\"usage\":{\"completion_tokens\":20}}\n\n"), h)
	stats := o.finish()
	if stats.TTFT == nil || *stats.TTFT < 1000 || stats.Output == nil || *stats.Output != 20 {
		t.Fatal(stats)
	}
}

func TestBenchmarkAndCancel(t *testing.T) {
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"usage\":{\"completion_tokens\":12},\"timings\":{\"predicted_per_second\":34}}\n\ndata: [DONE]\n\n")
	}))
	defer backend.Close()
	c := testConfig(t, fmt.Sprintf(`"backend_addr":%q,`, strings.TrimPrefix(backend.URL, "http://")))
	s := &server{cfg: c, current: "a", loadedDef: c.Models[0], backendID: "fake"}
	if w := adminPost(s, "benchmark", `{"models":["a","a"]}`); w.Code != 400 {
		t.Fatal(w.Code)
	}
	if w := adminPost(s, "benchmark", `{"models":["a"]}`); w.Code != 202 {
		t.Fatal(w.Code)
	}
	waitFor(t, func() bool { return !s.bench.snapshot().Running })
	results := s.bench.snapshot().Results
	if len(results) != 2 || results[0].TTFT == nil || results[0].Output == nil || *results[0].Output != 12 || results[1].Decode == nil || *results[1].Decode != 34 {
		t.Fatalf("%+v", results)
	}
	if _, err := s.acquire(t.Context(), "a", 1, true); err != nil {
		t.Fatal(err)
	}
	defer s.release()
	adminPost(s, "benchmark", `{"models":["b"]}`)
	waitFor(t, func() bool { return s.proxySnapshot(c).Queued == 1 })
	if w := adminPost(s, "benchmark", `{"models":["a"]}`); w.Code != 409 {
		t.Fatal(w.Code)
	}
	adminPost(s, "benchmark/stop", "{}")
	waitFor(t, func() bool { return s.bench.snapshot().Stopped })
	if p := s.proxySnapshot(c); p.Queued != 0 || p.Inflight != 1 || p.Current != "a" {
		t.Fatal(p)
	}
}

func TestAutomaticPruning(t *testing.T) {
	c := testConfig(t, `"history_retention":"1h",`)
	h := newHistory(time.Now(), c.retention)
	s := &server{cfg: c, history: h, reqs: newReqLog(), logs: newLogTail(nil)}
	old := time.Now().Add(-2 * time.Hour)
	s.lastErr, s.lastErrAt = "old", old
	s.logs.Write([]byte("old\n"))
	s.logs.times[0] = old
	s.logs.Write([]byte("fresh\n"))
	s.bench.status = benchStatus{Finished: old.UnixMilli(), Results: []benchResult{{Model: "old"}}}
	for i := range reqLogSize + 5 {
		e := s.reqs.begin("POST", "/x", "client")
		s.reqs.end(e, 200, 42)
		if i < reqLogSize {
			s.reqs.recent[i].Start = old.UnixMilli()
		}
	}
	h.minutes = append(h.minutes, minute{at: old})
	s.pruneHistory(false)
	lines, _, _, reset := s.logs.increment(2, "0")
	if !reset || len(lines) != 1 || lines[0] != "fresh" || len(s.reqs.snapshot().Recent) != 5 || len(s.bench.snapshot().Results) != 0 || s.lastErr != "" {
		t.Fatal("automatic cleanup failed")
	}
	if len(h.minutes) != 1 || !h.minutes[0].at.After(old) {
		t.Fatal("old samples retained")
	}
}

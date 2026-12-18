package main

import (
	"slices"
	"sort"
	"sync"
	"time"
)

// Сохраняем только измерения. Детализация ограничена и сроком, и количеством.
const (
	maxRequests    = 20000
	maxTransitions = 512
)

type measurement struct {
	at            time.Time
	model, client string
	failed        bool
	inferenceStats
}

type transition struct {
	At      int64   `json:"at"`
	From    string  `json:"from"`
	To      string  `json:"to"`
	Seconds float64 `json:"seconds"`
	Failed  bool    `json:"failed"`
}

type minute struct {
	at          time.Time
	seconds     [4]float64 // ожидание данных, генерация, смена модели, простой
	wh, covered float64
}

type history struct {
	mu                            sync.Mutex
	retention                     time.Duration
	last                          time.Time
	waiting, generating, changing int
	minutes                       []minute
	requests                      []measurement
	switches                      []transition
	truncatedAt                   time.Time
	resetAt                       time.Time
}

func newHistory(now time.Time, retention time.Duration) *history {
	return &history{last: now, resetAt: now, retention: retention}
}

func (h *history) setRetention(d time.Duration) {
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.retention = d
	h.pruneLocked(time.Now())
}

func (h *history) pruneLocked(now time.Time) {
	cutoff := now.Add(-h.retention)
	for len(h.minutes) > 0 && h.minutes[0].at.Before(cutoff) {
		h.minutes = h.minutes[1:]
	}
	for len(h.requests) > 0 && h.requests[0].at.Before(cutoff) {
		h.requests[0] = measurement{}
		h.requests = h.requests[1:]
	}
	for len(h.switches) > 0 && h.switches[0].At < cutoff.UnixMilli() {
		h.switches[0] = transition{}
		h.switches = h.switches[1:]
	}
}

// Делим время по границам минут. Параллельные запросы не удваивают время.
func (h *history) advanceLocked(now time.Time) {
	state := 3
	switch {
	case h.changing > 0:
		state = 2
	case h.generating > 0:
		state = 1
	case h.waiting > 0:
		state = 0
	}
	if now.Sub(h.last) > h.retention {
		h.last = now.Add(-h.retention)
	}
	for now.After(h.last) {
		at := h.last.Truncate(time.Minute)
		if len(h.minutes) == 0 || h.minutes[len(h.minutes)-1].at != at {
			h.minutes = append(h.minutes, minute{at: at})
		}
		end := at.Add(time.Minute)
		if end.After(now) {
			end = now
		}
		h.minutes[len(h.minutes)-1].seconds[state] += end.Sub(h.last).Seconds()
		h.last = end
	}
}

func (h *history) activity(wait, gen, change int) {
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.advanceLocked(time.Now())
	h.waiting += wait
	h.generating += gen
	h.changing += change
}

func (h *history) request(e reqEntry) {
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.requests) >= maxRequests {
		h.truncatedAt = h.requests[0].at
		h.requests[0] = measurement{}
		h.requests = h.requests[1:]
	}
	h.requests = append(h.requests, measurement{time.Now(), e.Model, e.Client, e.Status >= 400, e.inferenceStats})
}

func (h *history) transition(start time.Time, from, to string, err error) {
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if len(h.switches) >= maxTransitions {
		h.switches[0] = transition{}
		h.switches = h.switches[1:]
	}
	h.switches = append(h.switches, transition{time.Now().UnixMilli(), from, to, time.Since(start).Seconds(), err != nil})
}

type rollup struct {
	Name     string  `json:"name"`
	Requests int     `json:"requests"`
	Errors   int     `json:"errors"`
	Input    int64   `json:"input_tokens"`
	Output   int64   `json:"output_tokens"`
	Prefill  float64 `json:"prefill_sum"`
	Decode   float64 `json:"decode_sum"`
	TTFT     float64 `json:"ttft_sum_ms"`
	NIn      int     `json:"input_samples"`
	NOut     int     `json:"output_samples"`
	NPre     int     `json:"prefill_samples"`
	NDec     int     `json:"decode_samples"`
	NFirst   int     `json:"ttft_samples"`
}

func addMetric(rows map[string]*rollup, key string, r measurement) {
	v := rows[key]
	if v == nil {
		v = &rollup{Name: key}
		rows[key] = v
	}
	v.Requests++
	if r.failed {
		v.Errors++
	}
	if r.Input != nil {
		v.Input += int64(*r.Input)
		v.NIn++
	}
	if r.Output != nil {
		v.Output += int64(*r.Output)
		v.NOut++
	}
	if r.Decode != nil {
		v.Decode += *r.Decode
		v.NDec++
	}
	if r.Prefill != nil {
		v.Prefill += *r.Prefill
		v.NPre++
	}
	if r.TTFT != nil {
		v.TTFT += float64(*r.TTFT)
		v.NFirst++
	}
}

func ranking(rows map[string]*rollup) []*rollup {
	var out []*rollup
	for _, v := range rows {
		out = append(out, v)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Requests == out[j].Requests {
			return out[i].Name < out[j].Name
		}
		return out[i].Requests > out[j].Requests
	})
	return out
}

type historyReport struct {
	Retention float64        `json:"retention"`
	ResetAt   int64          `json:"reset_at"`
	Seconds   [4]float64     `json:"seconds"`
	Series    [60][4]float64 `json:"series"`
	KWh       float64        `json:"kwh"`
	Covered   float64        `json:"covered"`
	Price     float64        `json:"price"`
	Models    []*rollup      `json:"models"`
	Clients   []*rollup      `json:"clients"`
	Switches  []transition   `json:"switches"`
	Truncated bool           `json:"truncated"`
}

func (h *history) report(window time.Duration, price float64) (out historyReport) {
	if h == nil {
		return
	}
	h.mu.Lock()
	now := time.Now()
	h.advanceLocked(now)
	h.pruneLocked(now)
	window = min(h.retention, window)
	cutoff := now.Add(-window)
	out.ResetAt = h.resetAt.UnixMilli()
	out.Retention = h.retention.Seconds()
	out.Truncated = h.truncatedAt.After(cutoff)
	out.Price = price
	for _, b := range h.minutes {
		if b.at.Before(cutoff) {
			continue
		}
		i := min(59, int(b.at.Sub(cutoff).Seconds()*60/window.Seconds()))
		for j, seconds := range b.seconds {
			out.Seconds[j] += seconds
			out.Series[i][j] += seconds
		}
		out.Covered += b.covered
		out.KWh += b.wh / 1000
	}
	for i := len(h.switches) - 1; i >= 0 && h.switches[i].At >= cutoff.UnixMilli(); i-- {
		out.Switches = append(out.Switches, h.switches[i])
	}
	start := sort.Search(len(h.requests), func(i int) bool { return !h.requests[i].at.Before(cutoff) })
	events := slices.Clone(h.requests[start:])
	h.mu.Unlock()
	models, clients := map[string]*rollup{}, map[string]*rollup{}
	for _, e := range events {
		addMetric(models, e.model, e)
		addMetric(clients, e.client, e)
	}
	out.Models = ranking(models)
	out.Clients = ranking(clients)
	return
}

func (s *server) pruneHistory(reset bool) {
	h := s.history
	if h == nil {
		return
	}
	h.mu.Lock()
	now := time.Now()
	cutoff := now.Add(-h.retention)
	if reset {
		h.last, h.resetAt = now, now
		h.minutes, h.requests, h.switches = nil, nil, nil
		h.truncatedAt = time.Time{}
	} else {
		h.advanceLocked(now)
		h.pruneLocked(now)
	}
	h.mu.Unlock()
	s.mu.Lock()
	if reset || s.lastErrAt.Before(cutoff) {
		s.lastErr = ""
		s.lastErrAt = time.Time{}
	}
	s.mu.Unlock()
	s.reqs.prune(cutoff, reset)
	s.logs.prune(cutoff, reset)
	s.bench.prune(cutoff, reset)
	if s.mon != nil && reset {
		s.mon.mu.Lock()
		s.mon.cached = nil
		s.mon.mu.Unlock()
	}
}

func (s *server) clearHistory() { s.pruneHistory(true) }

// Лёгкий фоновый замер: без /metrics, /slots и датчиков дисков.
type powerMeter struct {
	rapl raplReader
	cpu  []cpuTimes
}

func (m *powerMeter) read(s *server) (watts, vram *float64) {
	s.mon.gpu.want()
	cards, n, _ := s.mon.gpu.get()
	cpu, dram, tdp, ok := m.rapl.read()
	var pct *float64
	cur := readCPUTimes()
	if len(cur) > 0 && len(m.cpu) > 0 {
		v := cpuPct(m.cpu[0], cur[0])
		pct = &v
	}
	m.cpu = cur
	if len(cards) == 0 || len(cards) != n {
		return nil, nil
	}
	used := 0.0
	complete, mem := true, true
	for _, g := range cards {
		if g.Power == nil {
			complete = false
		}
		if g.MemUsed == nil {
			mem = false
		} else {
			used += *g.MemUsed
		}
	}
	if mem {
		vram = &used
	}
	if p := estimatePower(s.cfgSnapshot(), cards, cpu, dram, tdp, ok, pct); complete && p != nil && p.CPUW != nil {
		watts = &p.TotalW
	}
	return
}

func (s *server) collectHistory() {
	ticker := time.NewTicker(10 * time.Second)
	defer ticker.Stop()
	var meter powerMeter
	meter.rapl.prime()
	meter.cpu = readCPUTimes()
	prev := time.Now()
	for range ticker.C {
		s.mu.Lock()
		closed := s.closing
		s.mu.Unlock()
		if closed {
			return
		}
		watts, _ := meter.read(s)
		h := s.history
		h.mu.Lock()
		now := time.Now()
		h.advanceLocked(now)
		if prev.Before(h.resetAt) {
			prev = h.resetAt
		}
		if dt := now.Sub(prev).Seconds(); watts != nil && dt > 0 && dt < 20 && len(h.minutes) > 0 {
			b := &h.minutes[len(h.minutes)-1]
			b.covered += dt
			b.wh += *watts * dt / 3600
		}
		prev = now
		h.mu.Unlock()
		s.pruneHistory(false)
	}
}

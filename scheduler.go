package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"net"
	"slices"
	"strconv"
	"strings"
	"time"
)

type SchedulerConfig struct {
	Strategy string `json:"strategy"`
	MaxQueue int    `json:"max_queue_size"`
	MaxBatch int    `json:"max_batch_size"`
	MaxWait  string `json:"max_wait"`
	wait     time.Duration
}

func (c *Config) defaults() error {
	host, port, err := net.SplitHostPort(c.BackendAddr)
	n, e := strconv.Atoi(port)
	if err != nil || host == "" || e != nil || n < 1 || n > 65535 {
		return fmt.Errorf("invalid backend_addr %q", c.BackendAddr)
	}
	for i, m := range c.Models {
		if m == nil {
			return fmt.Errorf("config: models[%d] must not be null", i)
		}
		m.Name = strings.TrimSpace(m.Name)
	}
	q := &c.Scheduler
	if q.Strategy == "" {
		q.Strategy = "group_by_model"
	}
	if q.MaxQueue == 0 {
		q.MaxQueue = 100
	}
	if q.MaxBatch == 0 {
		q.MaxBatch = 10
	}
	if q.MaxQueue < 1 || q.MaxBatch < 1 || (q.Strategy != "fifo" && q.Strategy != "group_by_model") {
		return errors.New("invalid scheduler settings")
	}
	if q.MaxWait == "" {
		q.MaxWait = "5m"
	}
	if q.wait, err = time.ParseDuration(q.MaxWait); err != nil || q.wait <= 0 {
		return errors.New("invalid scheduler.max_wait")
	}
	if c.FailureCooldown == "" {
		c.FailureCooldown = "5m"
	}
	if c.cooldown, err = time.ParseDuration(c.FailureCooldown); err != nil || c.cooldown <= 0 {
		return errors.New("invalid failure_cooldown")
	}
	if c.HistoryRetention == "" {
		c.HistoryRetention = "168h"
	}
	if c.retention, err = time.ParseDuration(c.HistoryRetention); err != nil || c.retention < time.Minute || c.retention > 30*24*time.Hour {
		return errors.New("history_retention must be between 1m and 720h")
	}
	if c.ElectricityPrice < 0 {
		return errors.New("electricity_price must be nonnegative")
	}
	return nil
}

var (
	errFull    = errors.New("model queue full")
	errRemoved = errors.New("canceled from dashboard")
)

type blockedError struct{ seconds int }

func (e *blockedError) Error() string {
	return fmt.Sprintf("model paused after repeated failures, retry in %ds", e.seconds)
}

type backendKey struct{}

type admission struct {
	id, addr, model string
	err             error
}

type ticket struct {
	ctx   context.Context
	name  string // empty = unload
	id    uint64
	count bool
	at    time.Time
	reply chan admission
}

type failure struct {
	count, crashes int
	until          time.Time
}

// Все поля защищены server.mu. Только один worker может менять процесс.
// Ожидание сети, сигнала и завершения процесса всегда вне mu.
type scheduler struct {
	pending                         []*ticket
	changing, initializing, closing bool
	batch                           int
	failures                        map[*ModelDef]failure
}

func (s *server) recordFailureLocked(m *ModelDef, crash bool) {
	if s.cfg.resolve(m.Name) != m {
		return
	}
	if s.failures == nil {
		s.failures = make(map[*ModelDef]failure)
	}
	f := s.failures[m]
	if crash {
		f.crashes++
	} else {
		f.count++
	}
	if f.count >= 3 || f.crashes >= 3 {
		f.until = time.Now().Add(s.cfg.cooldown)
	}
	s.failures[m] = f
}

func (s *server) blockedLocked(m *ModelDef) error {
	if f := s.failures[m]; !f.until.IsZero() {
		if d := time.Until(f.until); d > 0 {
			return &blockedError{int(d.Seconds()) + 1}
		}
		delete(s.failures, m)
	}
	return nil
}

func (s *server) acquire(ctx context.Context, name string, id uint64, count bool) (admission, error) {
	t := &ticket{ctx: ctx, name: name, id: id, count: count, at: time.Now(), reply: make(chan admission, 1)}
	s.mu.Lock()
	if limit := s.cfg.Scheduler.MaxQueue; count && limit > 0 && len(s.pending) >= limit {
		s.mu.Unlock()
		return admission{}, errFull
	}
	s.pending = append(s.pending, t)
	s.dispatchLocked(false)
	s.mu.Unlock()
	select {
	case a := <-t.reply:
		return a, a.err
	case <-ctx.Done():
		s.mu.Lock()
		s.dispatchLocked(false)
		s.mu.Unlock()
		// Если одновременно успели выдать слот, вернём его ровно один раз.
		a := <-t.reply
		if count && a.err == nil {
			s.release()
		}
		return admission{}, ctx.Err()
	}
}

func (s *server) admitLocked(count bool) admission {
	if count {
		s.inflight++
	}
	addr := s.activeAddr
	if addr == "" {
		addr = s.cfg.BackendAddr
	}
	return admission{id: s.backendID, addr: addr, model: s.current}
}

func (s *server) release() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.inflight--
	s.dispatchLocked(false)
}

func (s *server) finishLocked(i int, a admission) {
	s.pending[i].reply <- a
	s.pending = slices.Delete(s.pending, i, i+1)
}

func (s *server) phaseLocked(phase, target string) {
	if s.phase != phase || s.phaseTarget != target {
		s.phase, s.phaseTarget, s.phaseSince = phase, target, time.Now()
	}
}

// При конкуренции группируем только до первого из двух ограничений:
// размера группы и возраста самого старого запроса. Активные стримы не прерываем.
func (s *server) dispatchLocked(force bool) {
	for i := len(s.pending) - 1; i >= 0; i-- {
		t := s.pending[i]
		err := t.ctx.Err()
		if s.closing {
			err = errors.New("proxy stopping")
		}
		if t.name != "" && err == nil {
			m := s.cfg.resolve(t.name)
			if m == nil || m.Name != t.name {
				err = errors.New("model removed by config reload")
			} else {
				err = s.blockedLocked(m)
			}
		}
		if err != nil {
			s.finishLocked(i, admission{err: err})
		}
	}
	if s.changing || s.initializing || s.closing {
		return
	}
	q := s.cfg.Scheduler
	for len(s.pending) > 0 {
		first := s.pending[0]
		i := 0
		if first.name != "" && s.loadedDef != nil && s.loadedDef == s.cfg.resolve(s.current) && first.name != s.current &&
			q.Strategy == "group_by_model" && s.batch < q.MaxBatch && time.Since(first.at) < q.wait {
			for j, t := range s.pending {
				if !t.count || time.Since(t.at) >= q.wait {
					break
				}
				if t.name == s.current {
					i = j
					break
				}
			}
		}
		t := s.pending[i]
		m := s.cfg.resolve(t.name)
		if m != nil && s.current == m.Name && s.loadedDef == m {
			s.finishLocked(i, s.admitLocked(t.count))
			if t.count {
				s.batch++
			}
			continue
		}
		phase := "draining"
		if m == nil {
			phase = "unloading"
		}
		if s.inflight > 0 && !force {
			s.phaseLocked(phase, t.name)
			return
		}
		if m != nil {
			phase = "loading"
		}
		s.phaseLocked(phase, t.name)
		s.changing = true
		go s.change(s.cfg, m, t)
		return
	}
	s.batch = 0
	s.phaseLocked("", "")
}

func (s *server) change(c *Config, m *ModelDef, chosen *ticket) {
	started := time.Now()
	s.mu.Lock()
	from, oldAddr, managed := s.current, s.activeAddr, s.run != nil
	s.mu.Unlock()
	s.history.activity(0, 0, 1)
	var err error
	// В частности, после смены backend_addr не принимаем ответ постороннего
	// процесса за готовность только что запущенной модели.
	if m != nil && (!managed || c.BackendAddr != oldAddr && oldAddr != "") {
		if conn, e := net.DialTimeout("tcp", c.BackendAddr, time.Second); e == nil {
			conn.Close()
			err = fmt.Errorf("backend address %s is already in use", c.BackendAddr)
		}
	}
	if err == nil {
		s.stopCurrent()
	}
	var id string
	var cr *running
	if m != nil && err == nil {
		cr, err = s.start(c, m)
		if err == nil {
			id, err = waitReady(c, cr)
		}
		if err != nil {
			s.stopCurrent()
		}
	}
	s.history.activity(0, 0, -1)
	s.mu.Lock()
	defer s.mu.Unlock()
	if cr != nil && err == nil && (s.run != cr || cr.ctx.Err() != nil) {
		err = errors.New("backend exited before becoming ready")
	}
	if err != nil {
		err = fmt.Errorf("failed to load %s: %w", m.Name, err)
		s.lastErr, s.lastErrAt = err.Error(), time.Now()
		log.Print(err)
		s.recordFailureLocked(m, false)
	} else if m != nil {
		s.loadedDef, s.current, s.backendID, s.activeAddr = m, m.Name, id, c.BackendAddr
		s.loadedAt = time.Now()
		s.lastErr = ""
		// Хорошая загрузка сбрасывает ошибки запуска. Серии падений
		// уже запущенного процесса учитываются отдельно до минуты стабильности.
		if f := s.failures[m]; f.crashes == 0 {
			delete(s.failures, m)
		} else {
			f.count = 0
			s.failures[m] = f
		}
		log.Printf("model %s ready (backend id %q)", m.Name, id)
	}
	s.history.transition(started, from, chosen.name, err)
	s.batch = 0
	// Сначала отдаём результат инициатору. При ошибке отклоняем всю группу
	// одним ответом, иначе каждый ожидающий повторил бы дорогой запуск.
	for i := len(s.pending) - 1; i >= 0; i-- {
		t := s.pending[i]
		if t.ctx.Err() != nil {
			s.finishLocked(i, admission{err: t.ctx.Err()})
			continue
		}
		if t.name != chosen.name || (m != nil && s.cfg.resolve(t.name) != m) {
			continue
		}
		if err != nil {
			s.finishLocked(i, admission{err: err})
		} else if t == chosen {
			s.finishLocked(i, s.admitLocked(t.count))
			if t.count {
				s.batch++
			}
		}
	}
	s.changing = false
	s.dispatchLocked(false)
}

func (s *server) manageQueue(id uint64, cancel bool) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	for i, t := range s.pending {
		if id == 0 || t.id != id {
			continue
		}
		if cancel {
			s.finishLocked(i, admission{err: errRemoved})
		} else {
			copy(s.pending[1:i+1], s.pending[:i])
			s.pending[0] = t
			s.batch = s.cfg.Scheduler.MaxBatch
		}
		s.dispatchLocked(false)
		return true
	}
	return false
}

func (s *server) startBackground() {
	s.mu.Lock()
	s.initializing = true
	s.mu.Unlock()
	go s.collectHistory()
	go func() {
		s.adoptExisting()
		s.mu.Lock()
		s.initializing = false
		if dm := s.cfg.startupModel(); dm != nil && s.current == "" && len(s.pending) == 0 {
			s.pending = append(s.pending, &ticket{ctx: context.Background(), name: dm.Name, at: time.Now(), reply: make(chan admission, 1)})
		}
		s.dispatchLocked(false)
		s.mu.Unlock()
	}()
}

func (s *server) shutdownBackend() {
	s.mu.Lock()
	s.closing = true
	s.dispatchLocked(false)
	s.mu.Unlock()
	s.stopCurrent()
}

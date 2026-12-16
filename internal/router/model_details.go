/*
Copyright 2026.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package router

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"time"
)

// reasoningCapability marks a backend that takes a thinking level.
const reasoningCapability = "reasoning"

// loraCapability marks a backend that takes an adapter selection.
const loraCapability = "lora"

const (
	// detailsInterval is the self-report poll interval. Declared modelInfo needs
	// no polling, so this only has to beat a pod replacement.
	detailsInterval = 60 * time.Second
	// detailsTimeout bounds one /v1/models read. A parked engine refuses the
	// connection; the poll must not linger behind it.
	detailsTimeout = 2 * time.Second
	// detailsTTL is how long a self-report stays usable. Past it the field goes
	// unset rather than stale, because an engine that stopped answering may have
	// been replaced by one configured differently.
	detailsTTL = 30 * time.Minute
)

// discovered is what a running backend reported about itself.
type discovered struct {
	ContextLength    int32
	InputModalities  []string
	OutputModalities []string
	// ReasoningLevels names the thinking levels the backend accepts, in its
	// own vocabulary. ReasoningCapability without levels means the backend
	// thinks but named none: the proxy publishes the capability and no names
	// rather than inventing a vocabulary for it.
	ReasoningLevels     []string
	ReasoningCapability bool
	// LoraTags names the adapters the backend loaded (its --lora-tag values),
	// LoraVariants the selections it suggests offering, and LoraDefault the
	// selection a request that names none runs under. An engine that loaded no
	// adapter reports none of it.
	LoraTags     []string
	LoraVariants []string
	LoraDefault  string
	At           time.Time
}

// detailsCache holds the last self-report of each backend, keyed by backend
// name. Written only by the scraper, read by the model list handler.
type detailsCache struct {
	mu   sync.RWMutex
	by   map[string]discovered
	nowF func() time.Time
}

func newDetailsCache() *detailsCache {
	return &detailsCache{by: map[string]discovered{}, nowF: time.Now}
}

func (c *detailsCache) store(backend string, d discovered) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.by[backend] = d
}

// get returns a backend's self-report if it is still inside detailsTTL.
func (c *detailsCache) get(backend string) (discovered, bool) {
	c.mu.RLock()
	defer c.mu.RUnlock()
	d, ok := c.by[backend]
	if !ok {
		return discovered{}, false
	}
	if c.nowF().Sub(d.At) > detailsTTL {
		return discovered{}, false
	}
	return d, true
}

// DetailsScraper asks each local backend what it serves, so a backend whose
// modelInfo was never declared still describes itself. A parked engine has
// nothing to report and nothing here affects routing.
type DetailsScraper struct {
	disp     *Dispatcher
	client   *http.Client
	backends []*Backend
	cache    *detailsCache
	logger   *slog.Logger
}

// NewDetailsScraper indexes the local backends the proxy can address. Cloud
// providers list opaque ids and report no window or modalities. The cache it
// returns is the one the model list handler reads.
func NewDetailsScraper(cfg *Config, disp *Dispatcher, logger *slog.Logger) (*DetailsScraper, *detailsCache) {
	cache := newDetailsCache()
	s := &DetailsScraper{
		disp:   disp,
		cache:  cache,
		client: &http.Client{Timeout: detailsTimeout},
		logger: logger,
	}
	for i := range cfg.Backends {
		b := &cfg.Backends[i]
		if b.Tier == "local" && b.Address != "" {
			s.backends = append(s.backends, b)
		}
	}
	return s, cache
}

// HasTargets reports whether any backend can be asked.
func (s *DetailsScraper) HasTargets() bool { return len(s.backends) > 0 }

// Start polls every detailsInterval until ctx ends.
func (s *DetailsScraper) Start(ctx context.Context) {
	t := time.NewTicker(detailsInterval)
	defer t.Stop()
	for {
		s.pollOnce(ctx)
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

func (s *DetailsScraper) pollOnce(ctx context.Context) {
	for _, b := range s.backends {
		if d, ok := s.poll(ctx, b); ok {
			s.cache.store(b.Name, d)
		}
	}
}

// poll reads the backend's own /v1/models and takes the fields clients care
// about.
func (s *DetailsScraper) poll(ctx context.Context, b *Backend) (discovered, bool) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, b.Address+"/v1/models", nil)
	if err != nil {
		return discovered{}, false
	}
	if err := s.disp.applyCredentials(b, req); err != nil {
		return discovered{}, false
	}
	resp, err := s.client.Do(req)
	if err != nil {
		s.logger.Debug("model details poll failed", "backend", b.Name, "error", err)
		return discovered{}, false
	}
	defer func() {
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
	}()
	if resp.StatusCode != http.StatusOK {
		s.logger.Debug("model details poll not usable", "backend", b.Name, "status", resp.StatusCode)
		return discovered{}, false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return discovered{}, false
	}
	var payload struct {
		Data []detailsEntry `json:"data"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		s.logger.Debug("model details poll unreadable", "backend", b.Name, "error", err)
		return discovered{}, false
	}
	entry := pickDetailsEntry(payload.Data, b)
	if entry == nil {
		return discovered{}, false
	}
	d := discovered{At: s.cache.nowF()}
	if n := entry.MaxModelLen; n > 0 {
		d.ContextLength = n
	} else if entry.Meta.NCtx > 0 {
		d.ContextLength = entry.Meta.NCtx
	}
	d.InputModalities = append([]string(nil), entry.Architecture.InputModalities...)
	d.OutputModalities = append([]string(nil), entry.Architecture.OutputModalities...)
	if entry.Params.Reasoning != nil {
		d.ReasoningLevels = append([]string(nil), entry.Params.Reasoning.Supported...)
	}
	if entry.Params.Lora != nil {
		d.LoraTags = append([]string(nil), entry.Params.Lora.Supported...)
		d.LoraVariants = append([]string(nil), entry.Params.Lora.Variants...)
		d.LoraDefault = entry.Params.Lora.Default
	}
	for _, c := range entry.Capabilities {
		if c == reasoningCapability {
			d.ReasoningCapability = true
			break
		}
	}
	if d.ContextLength == 0 && len(d.InputModalities) == 0 && len(d.OutputModalities) == 0 &&
		len(d.ReasoningLevels) == 0 && !d.ReasoningCapability {
		return discovered{}, false
	}
	return d, true
}

// detailsEntry is one item of a backend's /v1/models listing, as far as the
// details poller cares. The spellings differ per engine: llama.cpp and Strata
// report meta.n_ctx, vLLM reports max_model_len, the architecture block is the
// OpenAI one, and params.reasoning.supported plus capabilities carry the
// thinking vocabulary an engine publishes about itself.
type detailsEntry struct {
	ID          string `json:"id"`
	AliasOf     string `json:"alias_of,omitempty"`
	MaxModelLen int32  `json:"max_model_len"`
	Meta        struct {
		NCtx int32 `json:"n_ctx"`
	} `json:"meta"`
	Architecture struct {
		InputModalities  []string `json:"input_modalities"`
		OutputModalities []string `json:"output_modalities"`
	} `json:"architecture"`
	Capabilities []string `json:"capabilities"`
	Params       struct {
		Reasoning *struct {
			Supported []string `json:"supported"`
		} `json:"reasoning"`
		Lora *struct {
			Supported []string `json:"supported"`
			Variants  []string `json:"variants"`
			Default   string   `json:"default"`
		} `json:"lora"`
	} `json:"params"`
}

// pickDetailsEntry chooses which item of a multi-model listing describes this
// backend: the id it expects upstream, then its own name, then its client-facing
// name, and failing all three the first primary entry - the single-item listing
// most engines return needs none of the matching. An aliased duplicate
// (alias_of set) never wins, so the primary entry's numbers are what gets
// recorded.
func pickDetailsEntry(data []detailsEntry, b *Backend) *detailsEntry {
	for _, want := range []string{b.outboundModel(), b.Name, b.DisplayName} {
		if want == "" {
			continue
		}
		for i := range data {
			if data[i].ID == want && data[i].AliasOf == "" {
				return &data[i]
			}
		}
	}
	for i := range data {
		if data[i].AliasOf == "" {
			return &data[i]
		}
	}
	if len(data) > 0 {
		return &data[0]
	}
	return nil
}

// modelEntry is one item of the proxy's own GET /v1/models answer.
type modelEntry struct {
	ID            string         `json:"id"`
	Object        string         `json:"object"`
	Created       int64          `json:"created"`
	OwnedBy       string         `json:"owned_by"`
	ContextLength int64          `json:"context_length,omitempty"`
	Capabilities  []string       `json:"capabilities,omitempty"`
	Meta          map[string]int `json:"meta,omitempty"`
	Architecture  map[string]any `json:"architecture,omitempty"`
	Params        map[string]any `json:"params,omitempty"`
}

// addCapability appends a capability the entry does not advertise yet.
func addCapability(caps []string, cap string) []string {
	for _, c := range caps {
		if c == cap {
			return caps
		}
	}
	return append(caps, cap)
}

// buildModelEntry describes one backend for the model list, filling from a
// self-report only what the declared modelInfo leaves unset.
func buildModelEntry(b *Backend, id, ownedBy string, now int64, live discovered, hasLive bool) modelEntry {
	e := modelEntry{ID: id, Object: "model", Created: now, OwnedBy: ownedBy}
	if len(b.Capabilities) > 0 {
		e.Capabilities = append([]string(nil), b.Capabilities...)
	}
	var ctxLen int64
	var inputs, outputs, levels []string
	var loraTags, loraVariants []string
	var loraDefault string
	// Declared values win: a pooled member is parked when a client reads this,
	// and only a running engine can fill what the declaration leaves unset.
	if b.ModelInfo != nil {
		ctxLen = b.ModelInfo.ContextLength
		inputs = append(inputs, b.ModelInfo.InputModalities...)
		outputs = append(outputs, b.ModelInfo.OutputModalities...)
		levels = append(levels, b.ModelInfo.ReasoningLevels...)
		if b.ModelInfo.Lora != nil {
			loraTags = append(loraTags, b.ModelInfo.Lora.Tags...)
			loraVariants = append(loraVariants, b.ModelInfo.Lora.Variants...)
			loraDefault = b.ModelInfo.Lora.Default
		}
	}
	if hasLive {
		if ctxLen == 0 && live.ContextLength > 0 {
			ctxLen = int64(live.ContextLength)
		}
		if len(inputs) == 0 {
			inputs = append(inputs, live.InputModalities...)
		}
		if len(outputs) == 0 {
			outputs = append(outputs, live.OutputModalities...)
		}
		if len(levels) == 0 {
			levels = append(levels, live.ReasoningLevels...)
		}
		if len(loraTags) == 0 {
			loraTags = append(loraTags, live.LoraTags...)
		}
		if len(loraVariants) == 0 {
			loraVariants = append(loraVariants, live.LoraVariants...)
		}
		if loraDefault == "" {
			loraDefault = live.LoraDefault
		}
		if live.ReasoningCapability {
			e.Capabilities = addCapability(e.Capabilities, reasoningCapability)
		}
	}
	e.Params = map[string]any{}
	if len(levels) > 0 {
		e.Params["reasoning"] = map[string]any{"supported": levels}
		e.Capabilities = addCapability(e.Capabilities, reasoningCapability)
	}
	if len(loraTags) > 0 {
		lora := map[string]any{"supported": loraTags}
		if len(loraVariants) > 0 {
			lora["variants"] = loraVariants
		}
		if loraDefault != "" {
			lora["default"] = loraDefault
		}
		e.Params["lora"] = lora
		e.Capabilities = addCapability(e.Capabilities, loraCapability)
	}
	if len(e.Params) == 0 {
		e.Params = nil
	}
	if ctxLen > 0 {
		e.ContextLength = ctxLen
		// Both spellings: llama.cpp and Strata report meta.n_ctx, OpenRouter-style
		// listings report context_length, and clients read one or the other.
		e.Meta = map[string]int{"n_ctx": int(ctxLen)}
	}
	if len(inputs) > 0 || len(outputs) > 0 {
		e.Architecture = map[string]any{}
		if len(inputs) > 0 {
			e.Architecture["input_modalities"] = inputs
		}
		if len(outputs) > 0 {
			e.Architecture["output_modalities"] = outputs
		}
		if len(inputs) > 0 && len(outputs) > 0 {
			e.Architecture["modality"] = strings.Join(inputs, "+") + "->" + strings.Join(outputs, "+")
		}
	}
	return e
}

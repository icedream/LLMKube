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
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"strconv"
	"strings"
)

// maxEmbeddingResponseBytes bounds what the proxy holds in memory to rewrite an
// embeddings response.
const maxEmbeddingResponseBytes = 64 << 20

// embeddingsPath is the mount path in Mount and the comparison in
// handleCompletion, so the truncation cannot be wired to a path that is never
// served.
const embeddingsPath = "/v1/embeddings"

// embeddingDimensionsRequest reads the OpenAI "dimensions" field from a request
// body. A missing, non-numeric, fractional or non-positive value yields 0, which
// leaves the request untouched: inventing a width from a malformed field would be
// worse than ignoring it.
func embeddingDimensionsRequest(body []byte) int {
	var payload struct {
		Dimensions json.RawMessage `json:"dimensions"`
	}
	if err := json.Unmarshal(body, &payload); err != nil || len(payload.Dimensions) == 0 {
		return 0
	}
	var n int
	if err := json.Unmarshal(payload.Dimensions, &n); err != nil {
		return 0
	}
	if n <= 0 {
		return 0
	}
	return n
}

// truncateEmbeddingResponse honours the "dimensions" field of an embeddings
// request by truncating each vector to that width and renormalising it to unit
// length. Truncation alone would change cosine ordering, so both steps or
// neither: what a Matryoshka model keeps in its leading dimensions is only a
// usable embedding once the prefix is normalised again.
//
// It returns true when it has already answered the client (a request for more
// dimensions than the model has, which is a 400 rather than a silently short
// vector) and the caller must stop. Every other outcome leaves resp.Body
// readable by the caller, including the untouched path, because reading the
// body consumes it.
func truncateEmbeddingResponse(w http.ResponseWriter, resp *http.Response, requested int, backend string, logger *slog.Logger) bool {
	if requested <= 0 || resp == nil || resp.StatusCode != http.StatusOK {
		return false
	}
	if strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		return false
	}

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxEmbeddingResponseBytes))
	_ = resp.Body.Close()
	restore := func(b []byte) {
		resp.Body = io.NopCloser(bytes.NewReader(b))
		resp.ContentLength = int64(len(b))
		resp.Header.Set("Content-Length", strconv.Itoa(len(b)))
	}
	if err != nil {
		writeError(w, http.StatusBadGateway, "reading the upstream embedding response: "+err.Error())
		return true
	}

	// The top level is kept as raw parts so usage, model and object reach the
	// client exactly as the upstream sent them.
	var top map[string]json.RawMessage
	if err := json.Unmarshal(body, &top); err != nil {
		restore(body)
		return false
	}
	var data []map[string]json.RawMessage
	if err := json.Unmarshal(top["data"], &data); err != nil || len(data) == 0 {
		restore(body)
		return false
	}

	vectors := make([][]float64, len(data))
	for i := range data {
		if err := json.Unmarshal(data[i]["embedding"], &vectors[i]); err != nil {
			// Not the shape this handler understands. Serve what came back
			// rather than guess: a reranker behind the same path looks like this.
			restore(body)
			logger.Warn("embeddings: response vector is not a number array, dimensions left alone",
				"backend", backend, "dimensions", requested)
			return false
		}
	}

	native := len(vectors[0])
	if native == 0 {
		restore(body)
		return false
	}
	if requested > native {
		writeError(w, http.StatusBadRequest, fmt.Sprintf(
			"dimensions %d requested, but %s returns %d dimensions natively", requested, backend, native))
		return true
	}
	if requested == native {
		restore(body)
		return false
	}

	for i := range data {
		encoded, err := json.Marshal(renormalise(vectors[i][:requested]))
		if err != nil {
			restore(body)
			return false
		}
		data[i]["embedding"] = encoded
	}
	encodedData, err := json.Marshal(data)
	if err != nil {
		restore(body)
		return false
	}
	top["data"] = encodedData
	encoded, err := json.Marshal(top)
	if err != nil {
		restore(body)
		return false
	}

	logger.Debug("embeddings: truncated to the requested dimensions",
		"backend", backend, "native", native, "dimensions", requested, "vectors", len(data))
	restore(encoded)
	return false
}

// renormalise scales the vector to unit length in place. A zero vector is left
// alone: there is nothing to rescale and dividing by its norm would produce NaN.
func renormalise(vec []float64) []float64 {
	var sum float64
	for _, v := range vec {
		sum += v * v
	}
	if sum == 0 {
		return vec
	}
	norm := math.Sqrt(sum)
	for i := range vec {
		vec[i] /= norm
	}
	return vec
}

/*
Copyright 2026 The llm-d Authors.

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

package preciseprefixcache

import (
	"context"
	"maps"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// TierSource gives the cached prefix of a request on cache tiers that an
// engine does not report block by block, for example a cache server that all
// pods of a node read. The producer writes the result into
// PrefixCacheMatchInfo.CachedBlocksByTier.
type TierSource interface {
	// TierPrefixTokens returns, for each endpoint, the number of prompt
	// tokens from the first token until the first token that the endpoint
	// cannot read from the tier, for each tier that the source owns. An
	// endpoint or a tier with no data is absent.
	TierPrefixTokens(ctx context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) map[datalayer.ID]map[string]int
}

// TierSourceHost is the part of the producer that a TierSource uses.
type TierSourceHost interface {
	// AddTierSource registers a source. Call it before the first request.
	AddTierSource(s TierSource)
	// KVBlockIndex returns the index of the producer, so a source can keep
	// its entries in the same index.
	KVBlockIndex() kvblock.Index
}

var _ TierSourceHost = &Producer{}

// AddTierSource implements TierSourceHost.
func (p *Producer) AddTierSource(s TierSource) {
	p.tierSources = append(p.tierSources, s)
}

// KVBlockIndex implements TierSourceHost.
func (p *Producer) KVBlockIndex() kvblock.Index { return p.kvBlockIndex }

// applyTierSources merges the tiers of each source into the results.
func (p *Producer) applyTierSources(ctx context.Context, request *scheduling.InferenceRequest,
	endpoints []scheduling.Endpoint, results []endpointResult,
) {
	for _, src := range p.tierSources {
		byEndpoint := src.TierPrefixTokens(ctx, request, endpoints)
		if len(byEndpoint) == 0 {
			continue
		}
		for i := range results {
			md := results[i].endpoint.GetMetadata()
			if md == nil {
				continue
			}
			results[i].info = mergeTierSource(results[i].info, byEndpoint[md.ID])
		}
	}
}

// mergeTierSource writes the tiers of a source into info. The value of the
// source replaces the value of a tier that info already has: the source owns
// its tiers. The unweighted cached-block counts grow to the longest tier. The
// weighted MatchBlocks does not change.
func mergeTierSource(info *attrprefix.PrefixCacheMatchInfo, tokens map[string]int) *attrprefix.PrefixCacheMatchInfo {
	if info == nil || len(tokens) == 0 || info.BlockSizeTokens() <= 0 {
		return info
	}
	tiers := maps.Clone(info.CachedBlocksByTier())
	if tiers == nil {
		tiers = map[string]int{}
	}
	longest := 0
	for tier, n := range tokens {
		blocks := min(n/info.BlockSizeTokens(), info.TotalBlocks())
		tiers[tier] = blocks
		longest = max(longest, blocks)
	}
	cached := max(info.CachedBlockCount(), longest)
	confirmed := max(info.ConfirmedCachedBlockCount(), longest)
	out := attrprefix.NewPrefixCacheMatchInfo(info.MatchBlocks(), info.TotalBlocks(), info.BlockSizeTokens()).
		WithCachedBlockCount(cached).
		WithConfirmedCachedBlockCount(confirmed).
		WithCachedBlocksByTier(tiers)
	if mm := info.MM(); mm != nil {
		out.WithMM(*mm)
	}
	return out
}

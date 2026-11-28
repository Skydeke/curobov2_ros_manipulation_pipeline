// SPDX-License-Identifier: Apache-2.0
//
// Host-only contract for the mapper's block-grid translation and wall-clock
// decay policy. No CUDA device, artifact or robot is required, so this runs in
// every `colcon test` invocation.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "curobo_mapper_runtime/mapper_policy.h"

namespace policy = curobo_mapper_runtime::policy;

namespace
{

policy::BlockGridState make_state(
  int capacity, int max_blocks, const std::vector<policy::BlockKey> & blocks)
{
  policy::BlockGridState state;
  state.capacity = capacity;
  state.hash_table.assign(static_cast<std::size_t>(capacity), policy::kEmpty);
  state.coords.assign(static_cast<std::size_t>(max_blocks) * 3, 0);
  state.slots.assign(static_cast<std::size_t>(max_blocks), -1);
  state.num_allocated = static_cast<std::int32_t>(blocks.size());
  for (std::size_t pool = 0; pool < blocks.size(); ++pool) {
    const auto & key = blocks[pool];
    int slot = policy::spatialHash(key.x, key.y, key.z, capacity);
    while (state.hash_table[static_cast<std::size_t>(slot)] != policy::kEmpty) {
      slot = (slot + 1) % capacity;
    }
    state.hash_table[static_cast<std::size_t>(slot)] =
      policy::packKey(key.x, key.y, key.z) | static_cast<std::int64_t>(pool);
    state.slots[pool] = slot;
    state.coords[pool * 3 + 0] = key.x;
    state.coords[pool * 3 + 1] = key.y;
    state.coords[pool * 3 + 2] = key.z;
  }
  state.free_list.assign(static_cast<std::size_t>(max_blocks), 0);
  state.free_count = 0;
  return state;
}

std::int32_t lookup(
  const policy::BlockGridState & state, const policy::BlockKey & key)
{
  int slot = policy::spatialHash(key.x, key.y, key.z, state.capacity);
  const std::int64_t wanted = policy::packKey(key.x, key.y, key.z);
  for (int probe = 0; probe < policy::kMaxProbeDistance; ++probe) {
    const std::int64_t entry = state.hash_table[static_cast<std::size_t>(slot)];
    if (entry == policy::kEmpty) {
      return -1;
    }
    if (policy::keyPart(entry) == wanted) {
      return policy::poolPart(entry);
    }
    slot = (slot + 1) % state.capacity;
  }
  return -1;
}

policy::BlockKey key_of(const policy::BlockGridState & state, int pool)
{
  const std::size_t base = static_cast<std::size_t>(pool) * 3;
  return {
    state.coords[base + 0], state.coords[base + 1], state.coords[base + 2]};
}

}  // namespace

TEST(MapperPolicy, KeyAndHashMatchPythonLayout)
{
  EXPECT_EQ(policy::packKey(0, 0, 0), static_cast<std::int64_t>(0x8004002000000000LL));
  EXPECT_TRUE(policy::unpackKey(policy::packKey(-1, 2, -3)) ==
    (policy::BlockKey{-1, 2, -3}));
  EXPECT_TRUE(policy::unpackKey(policy::packKey(4095, 4095, 4095)) ==
    (policy::BlockKey{4095, 4095, 4095}));
  const std::int64_t entry =
    policy::packKey(4, -4, 3) | static_cast<std::int64_t>(0x123456);
  EXPECT_EQ(policy::poolPart(entry), 0x123456);
  EXPECT_TRUE(policy::unpackKey(entry) == (policy::BlockKey{4, -4, 3}));

  // Python: spatial_hash(1,0,0,1024) == 93, (12,34,-56,97) == 37.
  EXPECT_EQ(policy::spatialHash(1, 0, 0, 1024), 93);
  EXPECT_EQ(policy::spatialHash(12, 34, -56, 97), 37);
  EXPECT_THROW(policy::spatialHash(0, 0, 0, 0), std::invalid_argument);
}

TEST(MapperPolicy, ExtentIsCentredAndCoversEveryVoxel)
{
  const auto even = policy::blockExtent(64, 64, 64, 8);
  EXPECT_EQ(even.min_x, -4);
  EXPECT_EQ(even.max_x, 3);
  EXPECT_TRUE(policy::blockInExtent(even, {-4, -4, -4}));
  EXPECT_TRUE(policy::blockInExtent(even, {3, 3, 3}));
  EXPECT_FALSE(policy::blockInExtent(even, {4, 0, 0}));
  EXPECT_FALSE(policy::blockInExtent(even, {0, 0, -5}));

  const auto odd = policy::blockExtent(40, 40, 40, 8);
  EXPECT_EQ(odd.min_x, -2);
  EXPECT_EQ(odd.max_x, 2);
  EXPECT_THROW(policy::blockExtent(0, 1, 1, 8), std::invalid_argument);
}

TEST(MapperPolicy, TranslationPreservesWorldPositionsWithoutSmear)
{
  const std::vector<policy::BlockKey> blocks{
    {0, 0, 0}, {-3, -3, -3}, {3, 3, 3}, {2, -1, 0}, {-2, 1, 2}};
  auto state = make_state(128, 32, blocks);
  const auto extent = policy::blockExtent(64, 64, 64, 8);

  const auto result = policy::shiftBlockGrid(state, 1, 0, 0, extent);
  ASSERT_EQ(result.moved, 5);
  ASSERT_EQ(result.dropped, 0);
  for (std::size_t pool = 0; pool < blocks.size(); ++pool) {
    const policy::BlockKey expected{
      static_cast<std::int32_t>(blocks[pool].x - 1), blocks[pool].y, blocks[pool].z};
    EXPECT_TRUE(key_of(state, static_cast<int>(pool)) == expected);
    // Same pool payload at the same world block: no resampling or duplication.
    EXPECT_EQ(lookup(state, expected), static_cast<std::int32_t>(pool));
    EXPECT_EQ(lookup(state, blocks[pool]), -1);
  }

  const auto back = policy::shiftBlockGrid(state, -1, 0, 0, extent);
  EXPECT_EQ(back.moved, 5);
  for (std::size_t pool = 0; pool < blocks.size(); ++pool) {
    EXPECT_TRUE(key_of(state, static_cast<int>(pool)) == blocks[pool]);
  }
}

TEST(MapperPolicy, TranslationDropsBlocksOutsideTheExtent)
{
  auto state = make_state(
    64, 16, {{3, 0, 0}, {-4, 0, 0}, {0, 0, 0}});
  const auto extent = policy::blockExtent(64, 64, 64, 8);
  const auto result = policy::shiftBlockGrid(state, 2, 0, 0, extent);
  EXPECT_EQ(result.moved, 2);
  EXPECT_EQ(result.dropped, 1);
  EXPECT_EQ(state.slots[1], -1);
  EXPECT_EQ(lookup(state, {-6, 0, 0}), -1);
  EXPECT_EQ(lookup(state, {1, 0, 0}), 0);
  EXPECT_EQ(lookup(state, {-2, 0, 0}), 2);
  EXPECT_EQ(state.free_count, 1);
  EXPECT_EQ(state.free_list[0], 1);
}

TEST(MapperPolicy, TranslationRejectsCorruptState)
{
  const auto extent = policy::blockExtent(64, 64, 64, 8);
  auto state = make_state(32, 8, {{0, 0, 0}});
  state.hash_table[static_cast<std::size_t>(state.slots[0])] =
    policy::packKey(7, 7, 7);
  EXPECT_THROW(
    policy::shiftBlockGrid(state, 1, 0, 0, extent), std::runtime_error);

  auto bad_alloc = make_state(32, 4, {{0, 0, 0}});
  bad_alloc.num_allocated = 99;
  EXPECT_THROW(
    policy::shiftBlockGrid(bad_alloc, 1, 0, 0, extent), std::invalid_argument);
}

TEST(MapperPolicy, FixedEpisodeAnchorNeverMovesStoredBlocks)
{
  // Fixed-anchor episodes do not call the translation at all; the only map
  // mutation allowed is an explicit clear. This pins the "no shift while the
  // base moves inside the box" invariant: a zero translation is a pure no-op
  // and a non-zero translation is the opt-in follow path.
  auto state = make_state(64, 16, {{0, 0, 0}, {1, 1, 1}});
  const auto before = state;
  const auto extent = policy::blockExtent(64, 64, 64, 8);
  const auto noop = policy::shiftBlockGrid(state, 0, 0, 0, extent);
  EXPECT_EQ(noop.moved, 2);
  EXPECT_EQ(noop.dropped, 0);
  EXPECT_EQ(state.hash_table, before.hash_table);
  EXPECT_EQ(state.coords, before.coords);
  EXPECT_EQ(state.slots, before.slots);
}

TEST(MapperPolicy, DecayFollowsWallClockAndCapsLongPauses)
{
  constexpr double half_life = 2.0;
  EXPECT_FLOAT_EQ(
    static_cast<float>(policy::decayFactorForElapsed(half_life, 0.0)), 1.0F);
  EXPECT_FLOAT_EQ(
    static_cast<float>(policy::decayFactorForElapsed(half_life, half_life)), 0.5F);
  EXPECT_FLOAT_EQ(
    static_cast<float>(policy::decayFactorForElapsed(half_life, 2.0 * half_life)),
    0.25F);
  EXPECT_FLOAT_EQ(
    static_cast<float>(policy::decayFactorForElapsed(half_life, 0.5 * half_life)),
    static_cast<float>(std::sqrt(0.5)));
  // A long pause must not wipe the map; two half-lives is the cap.
  EXPECT_FLOAT_EQ(
    static_cast<float>(policy::decayFactorForElapsed(half_life, 3600.0)), 0.25F);
  EXPECT_FLOAT_EQ(
    static_cast<float>(policy::decayFactorForElapsed(0.0, 10.0)), 1.0F);
  EXPECT_FLOAT_EQ(
    static_cast<float>(policy::decayFactorForElapsed(half_life, -1.0)), 1.0F);

  const double stepped =
    policy::decayFactorForElapsed(half_life, half_life) *
    policy::decayFactorForElapsed(half_life, half_life);
  EXPECT_NEAR(
    stepped, policy::decayFactorForElapsed(half_life, 2.0 * half_life), 1e-12);
}

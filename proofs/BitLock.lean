/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  BitLock
  ==================
  Root module for the Lean 4.35.0 (`Init`-only, zero external dependencies)
  formal verification suite accompanying BitLock (`950` unique `#print axioms`
  audited theorems across `39` directly imported proof modules, plus `4` `Rdna4*`
  submodules imported transitively by `Rdna4RuntimeAndSubformats` and `AxiomAudit`,
  totaling `44` `.lean` files in `proofs/BitLock/`).

  Used by:
    - `lake build` default library target `BitLock`
    - `lake env leanchecker --fresh BitLock` independent kernel replay

  Calls:
    - `BitLock.DyadicOctaveBijection`
    - `BitLock.Sparse2of4AndCoalescing`
    - `BitLock.EntropyAndAmortization`
    - `BitLock.ExactFunnelAndDirectLayout`
    - `BitLock.Hadamard64AndResidualPeeling`
    - `BitLock.ZeroDivergenceExpDeltaAndFunnel`
    - `BitLock.DirectMatrixCoreAndSuperacc`
    - `BitLock.Rdna4RuntimeAndSubformats`
    - `BitLock.VulkanPortableRuntime`
    - `BitLock.IntegerMantissaReductionAndZeroTies`
    - `BitLock.UniversalBf16DisjointTwoPlaneFormat`
    - `BitLock.UniversalVulkanRuntimeComplexity`
    - `BitLock.Bf16TwoPlanePrefillAndMoeCoopMat`
    - `BitLock.NextGenHardWalls`
    - `BitLock.NextGenCenteredRadix128Karatsuba`
    - `BitLock.NextGenBilinearGaugeAndModalCodecs`
    - `BitLock.NextGenChainedPopcountAndBlockCauchySchwarz`
    - `BitLock.NextGenLosslessOperational`
    - `BitLock.NextGenBitNest1RKaratsuba`
    - `BitLock.NextGenCrossRatioObstruction`
    - `BitLock.NextGenSubtractiveRadix128`
    - `BitLock.NextGenRank3CeilingAndCrtWall`
    - `BitLock.NextGenSubtractiveSevenOctaveSpec`
    - `BitLock.NextGenFp16SubtractiveFourOctaveSpec`
    - `BitLock.NextGenFp32SevenOctaveSplitDraftSpec`
    - `BitLock.NextGenInt8SplitDraftSpec`
    - `BitLock.NextGenGptqInt4SplitThreeBitCore`
    - `BitLock.NextGenNvfp4E2M1Delta4ScalesSpec`
    - `BitLock.NextGenFp8SevenOctaveSpec`
    - `BitLock.Qwen4GdnSpec`
    - `BitLock.Qwen4HcSpec`
    - `BitLock.Qwen4PleSpec`
    - `BitLock.Qwen4QsaSpec`
    - `BitLock.Qwen4Nvfp4KvAndYarnSpec`
    - `BitLock.UniversalStochasticSamplingSpec`
    - `BitLock.Qwen4VisionPosEmbedQ30`
    - `BitLock.NextGenExactKulischFallback`
    - `BitLock.PrefillMathProofs`
    - `BitLock.DecodeFusionProofs`
    - `BitLock.AxiomAudit`
-/

import BitLock.DyadicOctaveBijection
import BitLock.Sparse2of4AndCoalescing
import BitLock.EntropyAndAmortization
import BitLock.ExactFunnelAndDirectLayout
import BitLock.Hadamard64AndResidualPeeling
import BitLock.ZeroDivergenceExpDeltaAndFunnel
import BitLock.DirectMatrixCoreAndSuperacc
import BitLock.Rdna4RuntimeAndSubformats
import BitLock.VulkanPortableRuntime
import BitLock.IntegerMantissaReductionAndZeroTies
import BitLock.UniversalBf16DisjointTwoPlaneFormat
import BitLock.UniversalVulkanRuntimeComplexity
import BitLock.Bf16TwoPlanePrefillAndMoeCoopMat
import BitLock.NextGenHardWalls
import BitLock.NextGenCenteredRadix128Karatsuba
import BitLock.NextGenBilinearGaugeAndModalCodecs
import BitLock.NextGenChainedPopcountAndBlockCauchySchwarz
import BitLock.NextGenLosslessOperational
import BitLock.NextGenBitNest1RKaratsuba
import BitLock.NextGenCrossRatioObstruction
import BitLock.NextGenSubtractiveRadix128
import BitLock.NextGenRank3CeilingAndCrtWall
import BitLock.NextGenSubtractiveSevenOctaveSpec
import BitLock.NextGenFp16SubtractiveFourOctaveSpec
import BitLock.NextGenFp32SevenOctaveSplitDraftSpec
import BitLock.NextGenInt8SplitDraftSpec
import BitLock.NextGenGptqInt4SplitThreeBitCore
import BitLock.NextGenNvfp4E2M1Delta4ScalesSpec
import BitLock.NextGenFp8SevenOctaveSpec
import BitLock.Qwen4GdnSpec
import BitLock.Qwen4HcSpec
import BitLock.Qwen4PleSpec
import BitLock.Qwen4QsaSpec
import BitLock.Qwen4Nvfp4KvAndYarnSpec
import BitLock.UniversalStochasticSamplingSpec
import BitLock.Qwen4VisionPosEmbedQ30
import BitLock.NextGenExactKulischFallback
import BitLock.PrefillMathProofs
import BitLock.DecodeFusionProofs
import BitLock.AxiomAudit

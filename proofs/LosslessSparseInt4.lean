/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4
  ==================
  Root module for the Lean 4.35.0 (`Init`-only, zero external dependencies)
  formal verification suite accompanying BitLock (`673` exported theorems —
  `146` Primary + `527` Supporting — across eighteen proof modules, including four
  RDNA 4 runtime submodules, `VulkanPortableRuntime`,
  `IntegerMantissaReductionAndZeroTies`, `UniversalBf16DisjointTwoPlaneFormat`,
  zero-import standalone `UniversalVulkanRuntimeComplexity`,
  `Bf16TwoPlanePrefillAndMoeCoopMat`, `NextGenHardWalls`,
  `NextGenCenteredRadix128Karatsuba`, `NextGenBilinearGaugeAndModalCodecs`,
  `NextGenChainedPopcountAndBlockCauchySchwarz`, and `NextGenLosslessOperational`,
  plus `AxiomAudit`).

  Used by:
    - `lake build` default library target `LosslessSparseInt4`
    - `lake env leanchecker --fresh LosslessSparseInt4` independent kernel replay

  Calls:
    - `LosslessSparseInt4.DyadicOctaveBijection`
    - `LosslessSparseInt4.Sparse2of4AndCoalescing`
    - `LosslessSparseInt4.EntropyAndAmortization`
    - `LosslessSparseInt4.ExactFunnelAndDirectLayout`
    - `LosslessSparseInt4.Hadamard64AndResidualPeeling`
    - `LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel`
    - `LosslessSparseInt4.DirectMatrixCoreAndSuperacc`
    - `LosslessSparseInt4.Rdna4RuntimeAndSubformats`
    - `LosslessSparseInt4.VulkanPortableRuntime`
    - `LosslessSparseInt4.IntegerMantissaReductionAndZeroTies`
    - `LosslessSparseInt4.UniversalBf16DisjointTwoPlaneFormat`
    - `LosslessSparseInt4.UniversalVulkanRuntimeComplexity`
    - `LosslessSparseInt4.Bf16TwoPlanePrefillAndMoeCoopMat`
    - `LosslessSparseInt4.NextGenHardWalls`
    - `LosslessSparseInt4.NextGenCenteredRadix128Karatsuba`
    - `LosslessSparseInt4.NextGenBilinearGaugeAndModalCodecs`
    - `LosslessSparseInt4.NextGenChainedPopcountAndBlockCauchySchwarz`
    - `LosslessSparseInt4.NextGenLosslessOperational`
    - `LosslessSparseInt4.AxiomAudit`
-/

import LosslessSparseInt4.DyadicOctaveBijection
import LosslessSparseInt4.Sparse2of4AndCoalescing
import LosslessSparseInt4.EntropyAndAmortization
import LosslessSparseInt4.ExactFunnelAndDirectLayout
import LosslessSparseInt4.Hadamard64AndResidualPeeling
import LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel
import LosslessSparseInt4.DirectMatrixCoreAndSuperacc
import LosslessSparseInt4.Rdna4RuntimeAndSubformats
import LosslessSparseInt4.VulkanPortableRuntime
import LosslessSparseInt4.IntegerMantissaReductionAndZeroTies
import LosslessSparseInt4.UniversalBf16DisjointTwoPlaneFormat
import LosslessSparseInt4.UniversalVulkanRuntimeComplexity
import LosslessSparseInt4.Bf16TwoPlanePrefillAndMoeCoopMat
import LosslessSparseInt4.NextGenHardWalls
import LosslessSparseInt4.NextGenCenteredRadix128Karatsuba
import LosslessSparseInt4.NextGenBilinearGaugeAndModalCodecs
import LosslessSparseInt4.NextGenChainedPopcountAndBlockCauchySchwarz
import LosslessSparseInt4.NextGenLosslessOperational
import LosslessSparseInt4.NextGenBitNest1RKaratsuba
import LosslessSparseInt4.NextGenCrossRatioObstruction
import LosslessSparseInt4.NextGenSubtractiveRadix128
import LosslessSparseInt4.NextGenRank3CeilingAndCrtWall
import LosslessSparseInt4.NextGenSubtractiveSevenOctaveSpec
import LosslessSparseInt4.AxiomAudit

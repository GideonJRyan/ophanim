# Ophanim

**An experimental neural architecture investigating hard orthogonal decomposition, shared latent coordination, and state-dependent rotating attention.**

Ophanim explores whether separating latent representations into orthogonal streams, while coordinating them through a shared latent signal and state-dependent rotating attention, can improve neural information processing.

The architecture is motivated by a geometric interpretation of Ezekiel 1:15–21. Its mathematical formulation and computational implementation are treated as separate research questions: the geometric motivation does not itself establish the architecture's effectiveness.

## Research Overview

The proposed architecture investigates three central mechanisms:

1. **Hard orthogonal decomposition:** A latent representation is divided into orthogonal components rather than relying solely on a soft orthogonality penalty.
2. **Shared latent coordination:** A common latent signal receives information from the full input and coordinates the separate processing streams.
3. **State-dependent rotating attention:** Attention queries undergo rotations whose rates can depend on the shared latent state.

The broader mathematical formulation considers orthogonal subspaces and coupled dynamical processes. The current experimental implementation is a simplified operationalization of these ideas.

## Current Experimental Implementation

The November 2026 implementation uses:

- A shared input embedding.
- A hard coordinate split into two latent streams.
- A shared latent controller derived from the full input.
- Separate attention processing for each stream.
- State-dependent query rotations using equal-frequency two-dimensional rotation blocks.

**Implementation limitation:** The current model uses a hard coordinate split. It does not yet implement a freely learned pair of ambient orthogonal subspaces.

## Experimental Evaluation

The November 2026 rerun evaluates Ophanim on four tasks:

| Task | Research focus |
|---|---|
| Two-factor prediction | Representation of interacting latent factors |
| Shifting sine prediction | Adaptation to changing temporal patterns |
| Circular tracking | Prediction under noisy, changing dynamics |
| Rotated digit classification | Classification under rotational variation |

Additional experiments investigate:

- Matched-query and parameter-capacity controls.
- Constant-rate versus state-dependent rotation.
- Shared-driver versus independent-driver synchrony.
- Numerical gradient correctness.

The evaluation uses multiple random seeds and includes paired comparisons and confidence intervals.

## Preliminary Findings

The November 2026 experiments show:

- Positive matched-query performance differences on circular tracking.
- Positive performance differences on rotated digit classification, with much of the improvement attributable to the split architecture rather than rotation alone.
- No clear matched-query advantage on the two-factor and shifting-sine tasks.
- Evidence of a larger state-dependent rotation benefit in the shared-driver synchrony experiment than in the independent-driver condition.
- Successful finite-difference gradient checks for the tested model configurations.

These results are preliminary and specific to the implemented models and experimental tasks. They do not establish general superiority over existing neural architectures.

## Mathematical Audit

The mathematical audit examines:

- Exact orthogonality of the implemented split.
- Commutation and factorization properties of orthogonal generators.
- Conditions under which rotation produces circular or toroidal trajectories.
- Approximate orthogonality leakage bounds.
- Approximate generator commutator bounds.
- Numerical stability under repeated updates.
- The distinction between geometric orthogonality and statistical independence.
- Equivariance limitations under arbitrary linear transformations.

Numerical experiments support several of the tested properties. They should not be confused with general mathematical proofs.

## Current Limitations

The following remain open research questions:

1. A rigorous error-bound theorem with clearly stated assumptions and scope.
2. Generalization beyond the evaluated synthetic and benchmark tasks.
3. Whether the proposed architecture produces useful factor disentanglement.
4. Whether learned ambient orthogonal subspaces offer advantages over a fixed coordinate split.
5. The independent contribution of each architectural mechanism.
6. The relationship between the broader theoretical formulation and the current implementation.

## Repository Structure

```text
ophanim/
├── README.md
├── LICENSE
├── .gitignore
├── paper/
├── experiments/
│   └── november_2026/
├── mathematical_audit/
├── results/
│   └── november_2026/
├── archive/
│   └── early_implementations/
└── docs/
```

## Research Status

**Status:** Experimental research; theoretical and empirical validation ongoing.

The November 2026 rerun represents the current experimental milestone. Earlier implementations are retained in the archive for historical reference.

Ophanim is an ongoing investigation, not a claim of established architectural superiority.

## Reproducibility

The repository contains experimental implementations, analysis scripts, mathematical audit scripts, and recorded results.

The November 2026 experiment configuration and dependencies should be documented alongside the implementation before independent reproduction is claimed.

## License

See [LICENSE](LICENSE) for licensing information.

"""Downstream analyses on top of the frozen LingoCell models.

===================  =============================================================================
module               analyses
===================  =============================================================================
``annotate``         zero-shot annotation with text references; prototype-based annotation
``cluster``          Leiden clustering (NMI / ARI) and scIB integration metrics on identity embeddings
``describe``         field extraction from generated descriptions; gene-phrase association
``query``            natural-language queries and disease directions
``perturb``          single-gene and paired-gene semantic virtual perturbation
``spatial_annotate`` reference-free spatial cell-type annotation via expression prototypes
``niche``            niche stratification and composition-matched analysis
``spatial_perturb``  tissue axes, donor replacement, influence and program editing
``programs``         influence-associated gene programs and external program scoring
===================  =============================================================================
"""
from . import annotate, cluster, describe, niche, perturb, programs, query, spatial_annotate, spatial_perturb

__all__ = ["annotate", "cluster", "describe", "niche", "perturb", "programs", "query", "spatial_annotate",
           "spatial_perturb"]

.. meta::
  :description: Learn how Hyperloom autonomously optimizes large language model inference on AMD GPUs — from installation and the optimization loop to the reference pages.
  :keywords: Hyperloom, LLM inference, AMD GPU, optimization, agentic, ROCm, GEMM tuning, kernel optimization, throughput, InferenceSuite, documentation

***********************
Hyperloom documentation
***********************

ROCm Hyperloom is an autonomous agentic system that optimizes end-to-end LLM inference on AMD GPUs; see
:doc:`What is Hyperloom? </what-is-hyperloom>` for an overview.

The Hyperloom source code is hosted on GitHub at `https://github.com/AMD-AGI/Hyperloom <https://github.com/AMD-AGI/Hyperloom>`_.

.. grid:: 2
  :gutter: 3

  .. grid-item-card:: Install

    * :doc:`Install on Docker or bare metal </install/install>`

  .. grid-item-card:: Components

    * :doc:`Components </components/index>`
    * :doc:`Hyperloom optimization loop </conceptual/optimization-loop>`

  .. grid-item-card:: How to

    * :doc:`Run a Hyperloom session </how-to/run-multibranch>`
    * :doc:`Optimize your own workload </how-to/optimize-custom-workload>`
    * :doc:`Quantize a model with AMD Quark </how-to/quantization-quark>`
    * :doc:`Run several Hyperloom commands as one flow </how-to/run-a-flow-of-commands>`
    * :doc:`Run a hosted session on a new cluster </how-to/hosted-multibranch-new-cluster>`
    * :doc:`Run a session with an engine branch </how-to/engine-branch>`
    * :doc:`Review the agent map before the agent branches open </how-to/multibranch-review-gate>`
    * :doc:`Run a session on a framework built from its checkout </how-to/framework-from-checkout>`

  .. grid-item-card:: Reference

    * :doc:`API reference </reference/api-reference>`
    * :doc:`Environment variables </reference/environment-variables>`
    * :doc:`Authentication and credentials </reference/authentication>`
    * :doc:`Kernel optimization execution path </reference/kernel-execution-path>`
    * :doc:`InferenceSuite benchmark rounds </reference/inference-suite>`
    * :doc:`Operations and self-hosting </reference/operations>`
    * :doc:`Upgrade guide </reference/upgrade>`
    * :doc:`Session output schema </reference/session-breakdown>`
    * :doc:`Knowledge base integration </reference/integrate-kb>`
    * :doc:`Experience KB service </reference/experience-kb>`
    * :doc:`Troubleshooting </reference/troubleshooting>`

To contribute to the documentation, see `Contributing to Hyperloom <https://github.com/AMD-AGI/Hyperloom/blob/main/CONTRIBUTING.md>`_.

Hyperloom is released under the MIT license. For details, see the :doc:`License <license>` page.

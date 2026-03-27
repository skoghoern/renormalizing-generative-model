# renormalizing-generative-model

# compute_first_level_likelihood.py

## Overview
This script implements the foundational "first RG [Renormalisation Group] operator" (also known as a blocking transformation) described in the paper *From pixels to planning: scale-free active inference*. It executes the very first step of "automatic structure learning" required to build a Renormalising Generative Model (RGM) by mapping continuous image pixel values into a discrete state space. 

## Context within the Paper
The paper models deep hierarchical processes using discrete state-space models. To interface this discrete model with continuous sensory data (like images), the raw pixels must be translated into finite, discrete states. This script handles that exact translation pipeline:

1. **Spin-Block Transformation:** The script tessellates (partitions) training images into non-overlapping local groups of pixels using the `block_size` parameter.
2. **Singular Value Decomposition (SVD):** Each block is subjected to SVD to extract the dominant singular variates, effectively identifying the spatial pattern or features for that specific location.
3. **Quantisation:** The continuous SVD variates are quantised into a fixed number of discrete levels (defined by `n_bins`, which defaults to 7 as mentioned in the paper). 
4. **Likelihood Mapping Initialization:** By tracking how often each unique quantised state occurs across the training set, the script generates a state-to-count mapping. This mapping forms the foundational Dirichlet parameters (the lowest-level likelihood mapping, or $D$ tensor) used for the model's active inference.

## Parameters
* `images`: A list of continuous training images (2D arrays) to be processed.
* `block_size`: The dimensions of the local square partitions (e.g., `4` creates 4x4 pixel groups). 
* `n_bins`: The number of discrete quantisation levels to categorize the continuous SVD features into (defaults to 7).
* `n_components`: The number of dominant SVD singular values to retain for feature extraction per block.

## Outputs
* `likelihood_mapping`: A dictionary mapping each discovered discrete state tuple to its observation count. In the paper's architecture, this directly provides the Dirichlet counts for the lowest level's generative likelihoods.
* `bin_edges`: The computed symmetric boundaries used for quantisation. These are returned so that new, unseen data can be quantised using the exact same discrete state space during the testing/inference phase.

## Understanding the Output

When you run the script, it prints the learned likelihood mapping to the console:

> First-level Likelihood Mapping (Discrete States -> Count):<br>
> State (3, 3): Count = 61<br>
> State (2, 4): Count = 34<br>
> ...

* **`State (x, y)`:** Represents a specific, quantised visual pattern found in a local pixel block (e.g., a 4x4 patch). The numbers in the tuple are the discrete **bin indices** assigned to the top structural features (extracted via SVD) of that block. For instance, one state might represent a flat, uniform texture, while another represents a sharp edge.
* **`Count = z`:** The frequency of that specific visual pattern across all blocks in the training images. 
* **Context in the Paper:** In the *From pixels to planning* architecture, these empirical counts are used directly to formulate the **Dirichlet parameters** (the lowest-level likelihood mapping). This effectively translates continuous, complex pixel data into a finite, discrete state-space alphabet that the higher levels of the Renormalising Generative Model (RGM) use for active inference and structure learning.

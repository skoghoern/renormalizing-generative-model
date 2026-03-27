import numpy as np

def compute_first_level_likelihood(images, block_size=4, n_bins=7, n_components=2):
    """
    Compute the first-level likelihood mapping from training images.
    
    This function processes a list of grayscale images by partitioning each image into
    non-overlapping blocks of size (block_size x block_size). For each block, an SVD is performed.
    For each of the first `n_components` from the SVD, we compute a scalar feature:
    
        feature_i = s[i] * mean(U[:, i])
        
    where s[i] is the i-th singular value and U[:, i] is the corresponding left singular vector.
    The features (for each component) are then quantised into n_bins discrete levels using symmetric
    bin edges (centered on zero). The discrete state for a block is taken as the tuple of bin indices,
    and the likelihood mapping is obtained by counting how many times each unique state is observed.
    
    Parameters:
        images (list of np.ndarray): List of grayscale images (2D arrays) of shape (H, W).
        block_size (int): Size of each square block (default is 4).
        n_bins (int): Number of discrete bins per component (default is 7).
        n_components (int): Number of SVD components (per block) to use (default is 2).
        
    Returns:
        likelihood_mapping (dict): A dictionary mapping the discrete state (as a tuple) to its count.
                                   This forms the Dirichlet parameters for the likelihood.
        bin_edges (list of np.ndarray): A list containing the bin edge arrays for each component.
                                        These can be reused when quantising new data.
    """
    features_list = []  # Collect feature vectors for each block

    # Iterate over all training images
    for img_idx, image in enumerate(images):
        try:
            # If the image has multiple channels, average over them to convert to grayscale.
            if image.ndim == 3:
                image = np.mean(image, axis=2)
            H, W = image.shape
            n_blocks_h = H // block_size
            n_blocks_w = W // block_size

            # Process each block within the image
            for i in range(n_blocks_h):
                for j in range(n_blocks_w):
                    block = image[i * block_size:(i + 1) * block_size, j * block_size:(j + 1) * block_size].astype(float)
                    try:
                        U, s, Vt = np.linalg.svd(block, full_matrices=False)
                        # Compute a scalar feature for each component: s[i] * mean(U[:, i])
                        features = []
                        for comp in range(min(n_components, len(s))):
                            feature_val = s[comp] * np.mean(U[:, comp])
                            features.append(feature_val)
                        features_list.append(features)
                    except Exception as e:
                        # Skip block if SVD fails
                        print(f"Warning: SVD failed for image {img_idx}, block ({i}, {j}): {e}")
                        continue
        except Exception as e:
            print(f"Error processing image {img_idx}: {e}")
            continue

    # Convert list to array: shape (num_blocks, n_components)
    features_array = np.array(features_list)
    
    # Compute symmetric bin edges for each component, ensuring the bins are centered on zero.
    bin_edges = []
    for comp in range(n_components):
        comp_values = features_array[:, comp]
        max_abs_val = max(abs(comp_values.min()), abs(comp_values.max()))
        # Generate n_bins equally spaced bins from -max_abs_val to max_abs_val
        edges = np.linspace(-max_abs_val, max_abs_val, n_bins + 1)
        bin_edges.append(edges)
        
    # Quantise each feature vector into a discrete state (a tuple of bin indices)
    quantised_states = []
    for feat in features_array:
        state = []
        for comp in range(n_components):
            # np.digitize returns an index in 1 ... n_bins; convert to 0-indexed.
            bin_idx = np.digitize(feat[comp], bin_edges[comp]) - 1
            # Ensure bin index falls within [0, n_bins-1]
            bin_idx = min(max(bin_idx, 0), n_bins - 1)
            state.append(bin_idx)
        quantised_states.append(tuple(state))
    
    # Build the likelihood mapping by counting unique states.
    likelihood_mapping = {}
    for state in quantised_states:
        likelihood_mapping[state] = likelihood_mapping.get(state, 0) + 1
            
    return likelihood_mapping, bin_edges

if __name__ == "__main__":
    # Example usage:
    # Create dummy images for demonstration.
    num_images = 5
    image_height, image_width = 32, 32
    # Generate random images (values between 0 and 1)
    images = [np.random.rand(image_height, image_width) for _ in range(num_images)]
    
    likelihood_mapping, bin_edges = compute_first_level_likelihood(images)
    print("First-level Likelihood Mapping (Discrete States -> Count):")
    for state, count in likelihood_mapping.items():
        print(f"State {state}: Count = {count}")
from collections import deque

import cv2
import numpy as np


# ============================================================
# Utility
# ============================================================

def normalize_01(array):
    array = array.astype(np.float32)

    min_value = float(array.min())
    max_value = float(array.max())

    if max_value - min_value < 1e-8:
        return np.zeros_like(array, dtype=np.float32)

    return (array - min_value) / (max_value - min_value)


# ============================================================
# Remove small components
# ============================================================

def remove_small_components(mask, min_area=10):
    mask = (mask > 0).astype(np.uint8)

    if mask.sum() == 0:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    output = np.zeros_like(mask)

    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]

        if area >= min_area:
            output[labels == label] = 1

    return output


# ============================================================
# Probability-guided Region Growing
# ============================================================

def region_growing_from_probability(
    probability,
    seed_threshold=0.80,
    grow_threshold=0.35,
    min_seed_area=3,
    min_output_area=10,
    connectivity=8,
    close_kernel=3,
    fallback_mask=None,
):
    """
    Probability-guided seeded region growing.

    High-confidence probability:
        seed

    Lower-confidence probability:
        candidate region

    Example:
        p >= 0.80 -> seed
        p >= 0.35 -> allowed growing area
    """

    probability = np.asarray(probability, dtype=np.float32)
    probability = np.clip(probability, 0.0, 1.0)

    if grow_threshold >= seed_threshold:
        raise ValueError(
            "grow_threshold must be smaller than seed_threshold."
        )

    # Seed
    seed_mask = (probability >= seed_threshold).astype(np.uint8)
    seed_mask = remove_small_components(
        seed_mask,
        min_area=min_seed_area,
    )

    # No confident seed
    if seed_mask.sum() == 0:
        if fallback_mask is None:
            return np.zeros_like(
                probability,
                dtype=np.uint8,
            )
    
        fallback_mask = (fallback_mask > 0).astype(np.uint8)
    
        return remove_small_components(
            fallback_mask,
            min_area=min_output_area,
        )

    # Candidate area
    candidate_mask = (probability >= grow_threshold).astype(np.uint8)

    height, width = probability.shape
    grown = np.zeros((height, width), dtype=np.uint8)

    # Multi-seed queue
    seed_positions = np.argwhere(seed_mask > 0)
    queue = deque()

    for y, x in seed_positions:
        y = int(y)
        x = int(x)

        grown[y, x] = 1
        queue.append((y, x))

    if connectivity == 4:
        neighbors = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
        ]
    else:
        neighbors = [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ]

    # Region growing
    while queue:
        y, x = queue.popleft()

        for dy, dx in neighbors:
            ny = y + dy
            nx = x + dx

            if ny < 0 or ny >= height or nx < 0 or nx >= width:
                continue

            if grown[ny, nx]:
                continue

            if not candidate_mask[ny, nx]:
                continue

            grown[ny, nx] = 1
            queue.append((ny, nx))

    # Close small gaps
    if close_kernel > 1:
        kernel = np.ones(
            (close_kernel, close_kernel),
            dtype=np.uint8,
        )

        grown = cv2.morphologyEx(
            grown,
            cv2.MORPH_CLOSE,
            kernel,
        )

    return remove_small_components(
        grown,
        min_area=min_output_area,
    )

def region_growing_from_intensity(
    image,
    probability,
    seed_threshold=0.80,
    dark_threshold=0.45,
    seed_tolerance=0.20,
    region_tolerance=0.15,
    local_tolerance=0.10,
    min_seed_area=3,
    min_output_area=10,
    connectivity=8,
    close_kernel=3,
    blur_sigma=1.0,
    fallback_mask=None,
):
    """
    Probability-seeded, intensity-guided Region Growing.

    Probability:
        used ONLY to determine seeds.

    Image intensity:
        used to determine whether the region should grow.

    All intensity-related thresholds are defined
    in the normalized range [0, 1].

    Parameters
    ----------
    dark_threshold:
        Maximum intensity accepted as a dark-region candidate.

    seed_tolerance:
        Maximum difference from the initial seed intensity.

    region_tolerance:
        Maximum difference from the current region mean.

    local_tolerance:
        Maximum difference from the current neighboring pixel.
        This acts as a local edge-stopping criterion.
    """

    # ========================================================
    # Probability
    # ========================================================

    probability = np.asarray(
        probability,
        dtype=np.float32,
    )

    probability = np.clip(
        probability,
        0.0,
        1.0,
    )

    height, width = probability.shape

    # ========================================================
    # Image
    # ========================================================

    if image is None:
        raise ValueError(
            "image is required for "
            "intensity-based Region Growing."
        )

    image = np.asarray(
        image
    )

    # --------------------------------------------------------
    # BGR / RGB -> grayscale
    # --------------------------------------------------------

    if image.ndim == 3:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

    # --------------------------------------------------------
    # Resize to probability-map size
    # --------------------------------------------------------

    if image.shape != probability.shape:

        image = cv2.resize(
            image,
            (
                width,
                height,
            ),
            interpolation=cv2.INTER_LINEAR,
        )

    # --------------------------------------------------------
    # Normalize [0, 1]
    # --------------------------------------------------------

    image = image.astype(
        np.float32
    )

    if image.max() > 1.0:

        image = (
            image
            / 255.0
        )

    image = np.clip(
        image,
        0.0,
        1.0,
    )

    # --------------------------------------------------------
    # Slight smoothing
    #
    # Prevent Region Growing from stopping
    # because of single-pixel noise.
    # --------------------------------------------------------

    if blur_sigma > 0:

        image_for_growing = cv2.GaussianBlur(
            image,
            (0, 0),
            sigmaX=float(blur_sigma),
            sigmaY=float(blur_sigma),
        )

    else:

        image_for_growing = image

    # ========================================================
    # Probability-based seeds
    # ========================================================

    seed_mask = (
        probability
        >= float(seed_threshold)
    ).astype(
        np.uint8
    )

    seed_mask = remove_small_components(
        seed_mask,
        min_area=int(
            min_seed_area
        ),
    )

    # ========================================================
    # No seed
    # ========================================================

    if seed_mask.sum() == 0:

        if fallback_mask is None:

            return np.zeros_like(
                probability,
                dtype=np.uint8,
            )

        fallback_mask = (
            fallback_mask > 0
        ).astype(
            np.uint8
        )

        return remove_small_components(
            fallback_mask,
            min_area=int(
                min_output_area
            ),
        )

    # ========================================================
    # Neighbor definition
    # ========================================================

    if connectivity == 4:

        neighbors = [
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
        ]

    else:

        neighbors = [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ]

    # ========================================================
    # Treat each seed component independently
    # ========================================================

    num_labels, labels = (
        cv2.connectedComponents(
            seed_mask,
            connectivity=8,
        )
    )

    output = np.zeros(
        (
            height,
            width,
        ),
        dtype=np.uint8,
    )

    # ========================================================
    # Region Growing
    # ========================================================

    for label_id in range(
        1,
        num_labels,
    ):

        component_seed = (
            labels
            == label_id
        )

        seed_positions = np.argwhere(
            component_seed
        )

        if len(seed_positions) == 0:
            continue

        # ----------------------------------------------------
        # Seed intensity
        #
        # Median is more robust than mean.
        # ----------------------------------------------------

        seed_values = (
            image_for_growing[
                component_seed
            ]
        )

        seed_reference = float(
            np.median(
                seed_values
            )
        )

        # ----------------------------------------------------
        # Current region statistics
        # ----------------------------------------------------

        region_sum = float(
            seed_values.sum()
        )

        region_count = int(
            seed_values.size
        )

        # ----------------------------------------------------
        # State
        #
        # 0 = unvisited
        # 1 = accepted
        # 2 = rejected
        # ----------------------------------------------------

        state = np.zeros(
            (
                height,
                width,
            ),
            dtype=np.uint8,
        )

        queue = deque()

        for y, x in seed_positions:

            y = int(y)
            x = int(x)

            state[
                y,
                x,
            ] = 1

            queue.append(
                (
                    y,
                    x,
                )
            )

        # ====================================================
        # Grow
        # ====================================================

        while queue:

            y, x = queue.popleft()

            current_intensity = float(
                image_for_growing[
                    y,
                    x,
                ]
            )

            region_mean = (
                region_sum
                / max(
                    region_count,
                    1,
                )
            )

            for dy, dx in neighbors:

                ny = y + dy
                nx = x + dx

                # --------------------------------------------
                # Boundary
                # --------------------------------------------

                if (
                    ny < 0
                    or ny >= height
                    or nx < 0
                    or nx >= width
                ):
                    continue

                # Already processed
                if state[
                    ny,
                    nx,
                ] != 0:
                    continue

                candidate_intensity = float(
                    image_for_growing[
                        ny,
                        nx,
                    ]
                )

                # ============================================
                # Criterion 1:
                # absolute darkness
                # ============================================

                is_dark = (
                    candidate_intensity
                    <= float(
                        dark_threshold
                    )
                )

                # ============================================
                # Criterion 2:
                # similarity to original seed
                # ============================================

                similar_to_seed = (
                    abs(
                        candidate_intensity
                        - seed_reference
                    )
                    <= float(
                        seed_tolerance
                    )
                )

                # ============================================
                # Criterion 3:
                # similarity to current region
                # ============================================

                similar_to_region = (
                    abs(
                        candidate_intensity
                        - region_mean
                    )
                    <= float(
                        region_tolerance
                    )
                )

                # ============================================
                # Criterion 4:
                # local intensity change
                #
                # Stop when crossing an intensity boundary.
                # ============================================

                locally_similar = (
                    abs(
                        candidate_intensity
                        - current_intensity
                    )
                    <= float(
                        local_tolerance
                    )
                )

                # ============================================
                # Decision
                # ============================================

                if (
                    is_dark
                    and similar_to_seed
                    and similar_to_region
                    and locally_similar
                ):

                    state[
                        ny,
                        nx,
                    ] = 1

                    queue.append(
                        (
                            ny,
                            nx,
                        )
                    )

                    region_sum += (
                        candidate_intensity
                    )

                    region_count += 1

                else:

                    state[
                        ny,
                        nx,
                    ] = 2

        component_grown = (
            state == 1
        ).astype(
            np.uint8
        )

        output = np.maximum(
            output,
            component_grown,
        )

    # ========================================================
    # Morphological closing
    # ========================================================

    if close_kernel > 1:

        kernel = np.ones(
            (
                int(close_kernel),
                int(close_kernel),
            ),
            dtype=np.uint8,
        )

        output = cv2.morphologyEx(
            output,
            cv2.MORPH_CLOSE,
            kernel,
        )

    # ========================================================
    # Remove small components
    # ========================================================

    return remove_small_components(
        output,
        min_area=int(
            min_output_area
        ),
    )


# ============================================================
# Edge map for GVF
# ============================================================

def build_gvf_edge_map(
    image,
    probability,
    probability_weight=0.8,
    sigma=1.2,
):
    """
    Combine:

        probability boundary
        +
        image boundary

    A high probability_weight is recommended
    for iris abnormality segmentation.
    """

    probability = np.asarray(probability, dtype=np.float32)
    probability = np.clip(probability, 0.0, 1.0)

    # Probability edge
    prob_blur = cv2.GaussianBlur(
        probability,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
    )

    prob_gx = cv2.Sobel(
        prob_blur,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    prob_gy = cv2.Sobel(
        prob_blur,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
    )

    prob_edge = cv2.magnitude(prob_gx, prob_gy)
    prob_edge = normalize_01(prob_edge)

    if image is None:
        return prob_edge

    # Image edge
    image = np.asarray(image)

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = image.astype(np.float32)

    if image.max() > 1.0:
        image = image / 255.0

    if image.shape != probability.shape:
        image = cv2.resize(
            image,
            (probability.shape[1], probability.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    image_blur = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
    )

    image_gx = cv2.Sobel(
        image_blur,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    image_gy = cv2.Sobel(
        image_blur,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
    )

    image_edge = cv2.magnitude(image_gx, image_gy)
    image_edge = normalize_01(image_edge)

    probability_weight = float(probability_weight)

    edge_map = (
        probability_weight * prob_edge
        + (1.0 - probability_weight) * image_edge
    )

    return normalize_01(edge_map)


# ============================================================
# GVF
# ============================================================

def calculate_gvf(
    edge_map,
    mu=0.2,
    iterations=80,
    dt=0.1,
):
    """
    Numerical approximation of Gradient Vector Flow.

    u:
        horizontal force

    v:
        vertical force
    """

    edge_map = edge_map.astype(np.float32)

    fx = cv2.Sobel(
        edge_map,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    fy = cv2.Sobel(
        edge_map,
        cv2.CV_32F,
        0,
        1,
        ksize=3,
    )

    # Normalize initial gradient
    magnitude = np.sqrt(fx * fx + fy * fy)
    max_magnitude = float(magnitude.max())

    if max_magnitude > 1e-8:
        fx = fx / max_magnitude
        fy = fy / max_magnitude

    u = fx.copy()
    v = fy.copy()

    gradient_squared = fx * fx + fy * fy

    for _ in range(int(iterations)):
        laplacian_u = cv2.Laplacian(u, cv2.CV_32F)
        laplacian_v = cv2.Laplacian(v, cv2.CV_32F)

        u = u + dt * (
            mu * laplacian_u
            - gradient_squared * (u - fx)
        )

        v = v + dt * (
            mu * laplacian_v
            - gradient_squared * (v - fy)
        )

    # Normalize field
    magnitude = np.sqrt(u * u + v * v)
    max_magnitude = float(magnitude.max())

    if max_magnitude > 1e-8:
        u = u / max_magnitude
        v = v / max_magnitude

    return u.astype(np.float32), v.astype(np.float32)


# ============================================================
# Closed contour resampling
# ============================================================

def resample_closed_contour(
    points,
    number_of_points=120,
):
    points = np.asarray(points, dtype=np.float32)

    if len(points) < 3:
        return points

    closed = np.vstack([points, points[:1]])
    difference = np.diff(closed, axis=0)

    segment_lengths = np.sqrt(
        (difference * difference).sum(axis=1)
    )

    cumulative = np.concatenate([
        [0.0],
        np.cumsum(segment_lengths),
    ])

    total_length = float(cumulative[-1])

    if total_length < 1e-6:
        return points

    target = np.linspace(
        0.0,
        total_length,
        int(number_of_points),
        endpoint=False,
    )

    x = np.interp(
        target,
        cumulative,
        closed[:, 0],
    )

    y = np.interp(
        target,
        cumulative,
        closed[:, 1],
    )

    return np.stack([x, y], axis=1).astype(np.float32)


# ============================================================
# Sample vector field
# ============================================================

def sample_field(field, x, y):
    map_x = x.astype(np.float32).reshape(-1, 1)
    map_y = y.astype(np.float32).reshape(-1, 1)

    sampled = cv2.remap(
        field,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return sampled.reshape(-1)


# ============================================================
# GVF Snake
# ============================================================

def evolve_gvf_snake(
    contour,
    u,
    v,
    image_shape,
    iterations=100,
    alpha=0.10,
    beta=0.02,
    kappa=1.0,
    step=0.25,
    max_step=1.5,
    number_of_points=120,
    bounds=None,
):
    """
    GVF-guided active contour.

    alpha:
        tension / smoothness

    beta:
        rigidity

    kappa:
        strength of external GVF force
    """

    points = resample_closed_contour(
        contour,
        number_of_points=number_of_points,
    )

    if len(points) < 3:
        return points

    x = points[:, 0].copy()
    y = points[:, 1].copy()

    height, width = image_shape

    if bounds is None:
        x_min = 0
        y_min = 0
        x_max = width - 1
        y_max = height - 1
    else:
        x_min, y_min, x_max, y_max = bounds

    for iteration in range(int(iterations)):
        # GVF external force
        external_x = sample_field(u, x, y)
        external_y = sample_field(v, x, y)

        # Second derivative
        laplacian_x = (
            np.roll(x, 1)
            + np.roll(x, -1)
            - 2.0 * x
        )

        laplacian_y = (
            np.roll(y, 1)
            + np.roll(y, -1)
            - 2.0 * y
        )

        # Fourth derivative
        biharmonic_x = (
            np.roll(x, 2)
            - 4.0 * np.roll(x, 1)
            + 6.0 * x
            - 4.0 * np.roll(x, -1)
            + np.roll(x, -2)
        )

        biharmonic_y = (
            np.roll(y, 2)
            - 4.0 * np.roll(y, 1)
            + 6.0 * y
            - 4.0 * np.roll(y, -1)
            + np.roll(y, -2)
        )

        force_x = (
            alpha * laplacian_x
            - beta * biharmonic_x
            + kappa * external_x
        )

        force_y = (
            alpha * laplacian_y
            - beta * biharmonic_y
            + kappa * external_y
        )

        # Limit movement
        delta_x = step * force_x
        delta_y = step * force_y
        
        displacement = np.sqrt(
            delta_x * delta_x
            + delta_y * delta_y
        )
        
        scale = np.minimum(
            1.0,
            max_step / (displacement + 1e-8),
        )
        
        x = x + delta_x * scale
        y = y + delta_y * scale

        # Restrict movement
        x = np.clip(x, x_min, x_max)
        y = np.clip(y, y_min, y_max)

        # Keep points approximately equally spaced
        if (iteration + 1) % 10 == 0:
            resampled = resample_closed_contour(
                np.stack([x, y], axis=1),
                number_of_points=number_of_points,
            )

            x = resampled[:, 0]
            y = resampled[:, 1]

    return np.stack([x, y], axis=1)


# ============================================================
# GVF mask refinement
# ============================================================

def gvf_refinement(
    image,
    probability,
    initial_mask,
    probability_weight=0.8,
    edge_sigma=1.2,
    mu=0.2,
    gvf_iterations=80,
    gvf_dt=0.1,
    snake_iterations=100,
    alpha=0.10,
    beta=0.02,
    kappa=1.0,
    snake_step=0.25,
    max_step=1.5,
    number_of_points=120,
    bbox_margin=20,
    min_component_area=10,
    preserve_seed_threshold=0.80,
):
    probability = np.asarray(probability, dtype=np.float32)
    initial_mask = (initial_mask > 0).astype(np.uint8)

    initial_mask = remove_small_components(
        initial_mask,
        min_area=min_component_area,
    )

    if initial_mask.sum() == 0:
        return initial_mask

    # Edge map
    edge_map = build_gvf_edge_map(
        image=image,
        probability=probability,
        probability_weight=probability_weight,
        sigma=edge_sigma,
    )

    # GVF field
    u, v = calculate_gvf(
        edge_map,
        mu=mu,
        iterations=gvf_iterations,
        dt=gvf_dt,
    )

    # Initial contours
    contours, _ = cv2.findContours(
        initial_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    output = np.zeros_like(initial_mask)
    height, width = initial_mask.shape

    for contour in contours:
        if len(contour) < 3:
            continue

        contour_points = contour[:, 0, :].astype(np.float32)

        # Restrict contour movement to local region
        x, y, w, h = cv2.boundingRect(contour)

        x_min = max(0, x - bbox_margin)
        y_min = max(0, y - bbox_margin)
        x_max = min(width - 1, x + w + bbox_margin)
        y_max = min(height - 1, y + h + bbox_margin)

        refined_contour = evolve_gvf_snake(
            contour=contour_points,
            u=u,
            v=v,
            image_shape=(height, width),
            iterations=snake_iterations,
            alpha=alpha,
            beta=beta,
            kappa=kappa,
            step=snake_step,
            max_step=max_step,
            number_of_points=number_of_points,
            bounds=(x_min, y_min, x_max, y_max),
        )

        refined_contour = np.round(
            refined_contour
        ).astype(np.int32)

        cv2.fillPoly(
            output,
            [refined_contour],
            1,
        )

    # Preserve strong network predictions
    if preserve_seed_threshold is not None:
        strong_seed = (
            probability >= preserve_seed_threshold
        ).astype(np.uint8)

        output = np.maximum(
            output,
            strong_seed,
        )

    return remove_small_components(
        output,
        min_area=min_component_area,
    )


# ============================================================
# Main post-processing interface
# ============================================================

def refine_prediction(
    probability,
    baseline_prediction,
    image=None,
    config=None,
):
    """
    Returns:
        {
            "baseline": ...,
            "region_growing": ...,
            "gvf": ...,
            "region_growing_gvf": ...
        }

    baseline:
        Network prediction only.

    region_growing:
        Baseline probability -> Region Growing.

    gvf:
        Baseline mask -> GVF.

    region_growing_gvf:
        Region Growing mask -> GVF.
    """

    config = config or {}

    results = {
        "baseline": (baseline_prediction > 0).astype(np.uint8),
    }

    region_probability_cfg = config.get(
        "region_growing_from_probability",
        {},
    )

    region_intensity_cfg = config.get(
        "region_growing_from_intensity",
        {},
    )

    gvf_cfg = config.get(
        "gvf",
        {},
    )

    region_probability_enabled = region_probability_cfg.get(
        "enabled",
        False,
    )

    region_intensity_enabled = region_intensity_cfg.get(
        "enabled",
        False,
    )

    gvf_enabled = gvf_cfg.get(
        "enabled",
        False,
    )

    # ========================================================
    # Region probability Growing
    # ========================================================

    region_mask = None

    if region_probability_enabled:
        region_mask = region_growing_from_probability(
            probability=probability,
            seed_threshold=float(
                region_probability_cfg.get("seed_threshold", 0.80)
            ),
            grow_threshold=float(
                region_probability_cfg.get("grow_threshold", 0.35)
            ),
            min_seed_area=int(
                region_probability_cfg.get("min_seed_area", 3)
            ),
            min_output_area=int(
                region_probability_cfg.get("min_output_area", 10)
            ),
            connectivity=int(
                region_probability_cfg.get("connectivity", 8)
            ),
            close_kernel=int(
                region_probability_cfg.get("close_kernel", 3)
            ),
            fallback_mask=results["baseline"],
        )

        results["region_growing"] = region_mask

    # ========================================================
    # Region intensity Growing
    # ========================================================

    if region_intensity_enabled:
        region_mask = region_growing_from_intensity(
            image=image,
            probability=probability,
            seed_threshold=float(
                region_intensity_cfg.get("seed_threshold", 0.80)
            ),
            dark_threshold=float(
                region_intensity_cfg.get("dark_threshold", 0.45)
            ),
            seed_tolerance=float(
                region_intensity_cfg.get("seed_tolerance", 0.20)
            ),
        
            region_tolerance=float(
                region_intensity_cfg.get("region_tolerance", 0.15,)
            ),
        
            local_tolerance=float(
                region_intensity_cfg.get("local_tolerance", 0.10)
            ),
        
            blur_sigma=float(
                region_intensity_cfg.get("blur_sigma", 1.0)
            ),
        
            min_seed_area=int(
                region_intensity_cfg.get("min_seed_area", 3)
            ),
        
            min_output_area=int(
                region_intensity_cfg.get("min_output_area", 10)
            ),
        
            connectivity=int(
                region_intensity_cfg.get("connectivity", 8)
            ),
        
            close_kernel=int(
                region_intensity_cfg.get("close_kernel", 3)
            ),
        
            fallback_mask=results["baseline"],
        )

        results["region_growing"] = region_mask

    # ========================================================
    # GVF parameters
    # ========================================================

    if gvf_enabled:
        preserve_seed_threshold = gvf_cfg.get(
            "preserve_seed_threshold",
            0.80,
        )

        if preserve_seed_threshold is not None:
            preserve_seed_threshold = float(
                preserve_seed_threshold
            )

        gvf_parameters = {
            "probability_weight": float(
                gvf_cfg.get("probability_weight", 0.80)
            ),
            "edge_sigma": float(
                gvf_cfg.get("edge_sigma", 1.20)
            ),
            "mu": float(
                gvf_cfg.get("mu", 0.20)
            ),
            "gvf_iterations": int(
                gvf_cfg.get("gvf_iterations", 80)
            ),
            "gvf_dt": float(
                gvf_cfg.get("gvf_dt", 0.10)
            ),
            "snake_iterations": int(
                gvf_cfg.get("snake_iterations", 100)
            ),
            "alpha": float(
                gvf_cfg.get("alpha", 0.10)
            ),
            "beta": float(
                gvf_cfg.get("beta", 0.02)
            ),
            "kappa": float(
                gvf_cfg.get("kappa", 1.00)
            ),
            "snake_step": float(
                gvf_cfg.get("snake_step", 0.25)
            ),
            "max_step": float(
                gvf_cfg.get("max_step", 1.50)
            ),
            "number_of_points": int(
                gvf_cfg.get("number_of_points", 120)
            ),
            "bbox_margin": int(
                gvf_cfg.get("bbox_margin", 20)
            ),
            "min_component_area": int(
                gvf_cfg.get("min_component_area", 10)
            ),
            "preserve_seed_threshold": preserve_seed_threshold,
        }

        # ====================================================
        # Baseline -> GVF
        # ====================================================

        gvf_mask = gvf_refinement(
            image=image,
            probability=probability,
            initial_mask=results["baseline"],
            **gvf_parameters,
        )

        results["gvf"] = gvf_mask

        # ====================================================
        # Region Growing -> GVF
        # ====================================================

        if (region_probability_enabled or region_intensity_enabled) and region_mask is not None:
            region_growing_gvf_mask = gvf_refinement(
                image=image,
                probability=probability,
                initial_mask=region_mask,
                **gvf_parameters,
            )

            results["region_growing_gvf"] = (
                region_growing_gvf_mask
            )

    return results
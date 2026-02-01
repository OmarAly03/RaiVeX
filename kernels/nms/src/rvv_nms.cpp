#include <riscv_vector.h>
#include <cstddef>
#include <algorithm>
#include <cmath>
#include <cstring>
#include "../include/defs.h"
#include "rvv_defs.hpp"

using namespace std;

// Maximum sizes for static memory allocation
#define MAX_SPATIAL_DIMENSION 8192
#define MAX_SCORE_INDEX_PAIRS MAX_SPATIAL_DIMENSION
#define MAX_SELECTED_INDICES 4096

// Static arrays for NMS operations (per batch/class processing)
static float static_scores_arr[MAX_SCORE_INDEX_PAIRS];
static size_t static_indices_arr[MAX_SCORE_INDEX_PAIRS];
static float static_box_corners[MAX_SCORE_INDEX_PAIRS * 4];
static bool static_suppressed[MAX_SCORE_INDEX_PAIRS];
static uint32_t static_compress_indices[MAX_SPATIAL_DIMENSION];

// Static output array
static SelectedIndex static_selected_indices[MAX_SELECTED_INDICES];

// Score-index pair structure for static allocation
struct ScoreIndexPair {
    float score;
    size_t index;
};
static ScoreIndexPair static_score_index_pairs[MAX_SCORE_INDEX_PAIRS];

float compute_iou_rvv(const float* box1, const float* box2, int center_point_box) {
    float converted_box1[4], converted_box2[4];

    if (center_point_box == CENTER_FORMAT) {
        convert_box_format(box1, converted_box1, CENTER_FORMAT, CORNER_FORMAT);
        convert_box_format(box2, converted_box2, CENTER_FORMAT, CORNER_FORMAT);
        box1 = converted_box1;
        box2 = converted_box2;
    }

    size_t vl = 2;
    auto b1_xy1 = VECTOR_LOAD<float, M1>(box1, vl);
    auto b1_xy2 = VECTOR_LOAD<float, M1>(box1 + 2, vl);

    auto b2_xy1 = VECTOR_LOAD<float, M1>(box2, vl);
    auto b2_xy2 = VECTOR_LOAD<float, M1>(box2 + 2, vl);

    auto inter_xy1 = VECTOR_MAX<float, M1>(b1_xy1, b2_xy1, vl);
    auto inter_xy2 = VECTOR_MIN<float, M1>(b1_xy2, b2_xy2, vl);

    auto inter_wh = VECTOR_SUB<float, M1>(inter_xy2, inter_xy1, vl);
    inter_wh = VECTOR_MAX<float, M1>(inter_wh, 0.0f, vl);

    auto inter_w = VECTOR_EXTRACT_SCALAR<float, M1>(VECTOR_SLIDEDOWN<float, M1>(inter_wh, 1, vl));
    auto inter_h = VECTOR_EXTRACT_SCALAR<float, M1>(inter_wh);
    float inter_area = inter_w * inter_h;

    auto b1_wh = VECTOR_SUB<float, M1>(b1_xy2, b1_xy1, vl);
    auto area1 = VECTOR_EXTRACT_SCALAR<float, M1>(b1_wh) * VECTOR_EXTRACT_SCALAR<float, M1>(VECTOR_SLIDEDOWN<float, M1>(b1_wh, 1, vl));

    auto b2_wh = VECTOR_SUB<float, M1>(b2_xy2, b2_xy1, vl);
    auto area2 = VECTOR_EXTRACT_SCALAR<float, M1>(b2_wh) * VECTOR_EXTRACT_SCALAR<float, M1>(VECTOR_SLIDEDOWN<float, M1>(b2_wh, 1, vl));

    float union_area = area1 + area2 - inter_area;

    return union_area > 0 ? inter_area / union_area : 0;
}

// Helper: Fast overlap check using separating axis test
// Returns true if boxes overlap at all, false if completely separated
inline bool can_boxes_overlap(const float* box1, const float* box2) {
    // box format: [y1, x1, y2, x2] in corner format
    // Quick rejection: if boxes don't overlap at all, IoU = 0
    return !(box1[2] < box2[0] || box2[2] < box1[0] ||  // no y overlap
             box1[3] < box2[1] || box2[3] < box1[1]);   // no x overlap
}

// Module: Pre-convert all candidate boxes to corner format for fast overlap checks
void preconvert_boxes_to_corner_format(
    const float* boxes,
    const ScoreIndexPair* score_index_pairs,
    size_t n,
    size_t batch, size_t spatial_dimension,
    int center_point_box,
    float* box_corners
) {
    for (size_t i = 0; i < n; i++) {
        size_t box_idx = score_index_pairs[i].index;
        const float* box = &boxes[batch * spatial_dimension * 4 + box_idx * 4];
        if (center_point_box == CENTER_FORMAT) {
            convert_box_format(box, &box_corners[i * 4], CENTER_FORMAT, CORNER_FORMAT);
        } else {
            memcpy(&box_corners[i * 4], box, 4 * sizeof(float));
        }
    }
}

// Module: Sort score-index pairs by score in descending order
void sort_by_score_descending(ScoreIndexPair* score_index_pairs, size_t n) {
    sort(score_index_pairs, score_index_pairs + n,
         [](const ScoreIndexPair& a, const ScoreIndexPair& b) {
             return a.score > b.score;  // Descending order by score
         });
}

// Module: Apply greedy NMS suppression with fast overlap rejection
size_t apply_greedy_suppression(
    const ScoreIndexPair* score_index_pairs,
    size_t n,
    const float* box_corners,
    bool* suppressed,
    size_t batch, size_t cls,
    int64_t max_output_boxes_per_class,
    float iou_threshold,
    SelectedIndex* selected_indices,
    size_t current_selected_count
) {
    if (n == 0) return current_selected_count;

    memset(suppressed, false, n * sizeof(bool));
    int64_t selected_count = 0;
    size_t output_idx = current_selected_count;

    for (size_t i = 0; i < n && selected_count < max_output_boxes_per_class; i++) {
        if (suppressed[i]) continue;

        size_t box_idx = score_index_pairs[i].index;
        if (output_idx < MAX_SELECTED_INDICES) {
            selected_indices[output_idx].batch_index = static_cast<int64_t>(batch);
            selected_indices[output_idx].class_index = static_cast<int64_t>(cls);
            selected_indices[output_idx].box_index = static_cast<int64_t>(box_idx);
            output_idx++;
        }
        selected_count++;

        const float* current_box = &box_corners[i * 4];

        for (size_t j = i + 1; j < n; j++) {
            if (suppressed[j]) continue;

            const float* other_box = &box_corners[j * 4];

            // Fast rejection: skip IoU computation if boxes don't overlap
            if (!can_boxes_overlap(current_box, other_box)) {
                continue;
            }

            float iou = compute_iou_rvv(current_box, other_box, CORNER_FORMAT);
            if (iou > iou_threshold) {
                suppressed[j] = true;
            }
        }
    }

    return output_idx;
}

// NMS implementation with RVV m1
NMSResult nms_e32m1(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
) {
    NMSResult result = {static_selected_indices, 0};

    if (max_output_boxes_per_class == 0) {
        return result;
    }

    for (size_t batch = 0; batch < num_batches; batch++) {
        for (size_t cls = 0; cls < num_classes; cls++) {
            size_t score_pair_count = 0;

			for (size_t i = 0; i < spatial_dimension; i += SET_VECTOR_LENGTH_MAX<float, M1>()) {
				size_t vl = SET_VECTOR_LENGTH<float, M1>(spatial_dimension - i);
                size_t score_idx = batch * num_classes * spatial_dimension + cls * spatial_dimension + i;

                auto vscores = VECTOR_LOAD<float, M1>(&scores[score_idx], vl);
                auto vthreshold = VECTOR_MOVE<float, M1>(score_threshold, vl);
                auto mask = VECTOR_GE<float, M1>(vscores, vthreshold, vl);

                size_t count = VECTOR_COUNT_POP(mask, vl);
                if (count > 0) {
                    auto all_indices = VECTOR_VID<uint32_t, M1>(vl);
                    auto selected_indices_vec = VECTOR_COMPRESS<uint32_t, M1>(all_indices, mask, vl);
                    VECTOR_STORE<uint32_t, M1>(static_compress_indices, selected_indices_vec, count);
                    for (size_t k = 0; k < count && score_pair_count < MAX_SCORE_INDEX_PAIRS; k++) {
                        size_t j = static_compress_indices[k];
                        static_score_index_pairs[score_pair_count].score = scores[score_idx + j];
                        static_score_index_pairs[score_pair_count].index = i + j;
                        score_pair_count++;
                    }
                }
            }

            sort_by_score_descending(static_score_index_pairs, score_pair_count);

            // Pre-convert boxes and apply greedy suppression
            preconvert_boxes_to_corner_format(boxes, static_score_index_pairs, score_pair_count, batch, spatial_dimension, center_point_box, static_box_corners);
            result.count = apply_greedy_suppression(static_score_index_pairs, score_pair_count, static_box_corners, static_suppressed, batch, cls, max_output_boxes_per_class, iou_threshold, static_selected_indices, result.count);
        }
    }

    return result;
}

// NMS implementation with RVV m2
NMSResult nms_e32m2(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
) {
    NMSResult result = {static_selected_indices, 0};

    if (max_output_boxes_per_class == 0) {
        return result;
    }

    for (size_t batch = 0; batch < num_batches; batch++) {
        for (size_t cls = 0; cls < num_classes; cls++) {
            size_t score_pair_count = 0;

			for (size_t i = 0; i < spatial_dimension; i += SET_VECTOR_LENGTH_MAX<float, M2>()) {
				size_t vl = SET_VECTOR_LENGTH<float, M2>(spatial_dimension - i);
                size_t score_idx = batch * num_classes * spatial_dimension + cls * spatial_dimension + i;

                auto vscores = VECTOR_LOAD<float, M2>(&scores[score_idx], vl);
                auto vthreshold = VECTOR_MOVE<float, M2>(score_threshold, vl);
                auto mask = VECTOR_GE<float, M2>(vscores, vthreshold, vl);

                size_t count = VECTOR_COUNT_POP(mask, vl);
                if (count > 0) {
                    auto all_indices = VECTOR_VID<uint32_t, M2>(vl);
                    auto selected_indices_vec = VECTOR_COMPRESS<uint32_t, M2>(all_indices, mask, vl);
                    VECTOR_STORE<uint32_t, M2>(static_compress_indices, selected_indices_vec, count);
                    for (size_t k = 0; k < count && score_pair_count < MAX_SCORE_INDEX_PAIRS; k++) {
                        size_t j = static_compress_indices[k];
                        static_score_index_pairs[score_pair_count].score = scores[score_idx + j];
                        static_score_index_pairs[score_pair_count].index = i + j;
                        score_pair_count++;
                    }
                }
            }

            sort_by_score_descending(static_score_index_pairs, score_pair_count);

            // Pre-convert boxes and apply greedy suppression
            preconvert_boxes_to_corner_format(boxes, static_score_index_pairs, score_pair_count, batch, spatial_dimension, center_point_box, static_box_corners);
            result.count = apply_greedy_suppression(static_score_index_pairs, score_pair_count, static_box_corners, static_suppressed, batch, cls, max_output_boxes_per_class, iou_threshold, static_selected_indices, result.count);
        }
    }

    return result;
}

// NMS implementation with RVV m4
NMSResult nms_e32m4(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
) {
    NMSResult result = {static_selected_indices, 0};

    if (max_output_boxes_per_class == 0) {
        return result;
    }

    for (size_t batch = 0; batch < num_batches; batch++) {
        for (size_t cls = 0; cls < num_classes; cls++) {
            size_t score_pair_count = 0;

			for (size_t i = 0; i < spatial_dimension; i += SET_VECTOR_LENGTH_MAX<float, M4>()) {
				size_t vl = SET_VECTOR_LENGTH<float, M4>(spatial_dimension - i);
                size_t score_idx = batch * num_classes * spatial_dimension + cls * spatial_dimension + i;

                auto vscores = VECTOR_LOAD<float, M4>(&scores[score_idx], vl);
                auto vthreshold = VECTOR_MOVE<float, M4>(score_threshold, vl);
                auto mask = VECTOR_GE<float, M4>(vscores, vthreshold, vl);

                size_t count = VECTOR_COUNT_POP(mask, vl);
                if (count > 0) {
                    auto all_indices = VECTOR_VID<uint32_t, M4>(vl);
                    auto selected_indices_vec = VECTOR_COMPRESS<uint32_t, M4>(all_indices, mask, vl);
                    VECTOR_STORE<uint32_t, M4>(static_compress_indices, selected_indices_vec, count);
                    for (size_t k = 0; k < count && score_pair_count < MAX_SCORE_INDEX_PAIRS; k++) {
                        size_t j = static_compress_indices[k];
                        static_score_index_pairs[score_pair_count].score = scores[score_idx + j];
                        static_score_index_pairs[score_pair_count].index = i + j;
                        score_pair_count++;
                    }
                }
            }

            sort_by_score_descending(static_score_index_pairs, score_pair_count);

            // Pre-convert boxes and apply greedy suppression
            preconvert_boxes_to_corner_format(boxes, static_score_index_pairs, score_pair_count, batch, spatial_dimension, center_point_box, static_box_corners);
            result.count = apply_greedy_suppression(static_score_index_pairs, score_pair_count, static_box_corners, static_suppressed, batch, cls, max_output_boxes_per_class, iou_threshold, static_selected_indices, result.count);
        }
    }

    return result;
}

// NMS implementation with RVV m8
NMSResult nms_e32m8(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
) {
    NMSResult result = {static_selected_indices, 0};

    if (max_output_boxes_per_class == 0) {
        return result;
    }

    for (size_t batch = 0; batch < num_batches; batch++) {
        for (size_t cls = 0; cls < num_classes; cls++) {
            size_t score_pair_count = 0;

			for (size_t i = 0; i < spatial_dimension; i += SET_VECTOR_LENGTH_MAX<float, M8>()) {
				size_t vl = SET_VECTOR_LENGTH<float, M8>(spatial_dimension - i);
                size_t score_idx = batch * num_classes * spatial_dimension + cls * spatial_dimension + i;

                auto vscores = VECTOR_LOAD<float, M8>(&scores[score_idx], vl);
                auto vthreshold = VECTOR_MOVE<float, M8>(score_threshold, vl);
                auto mask = VECTOR_GE<float, M8>(vscores, vthreshold, vl);

                size_t count = VECTOR_COUNT_POP(mask, vl);
                if (count > 0) {
                    auto all_indices = VECTOR_VID<uint32_t, M8>(vl);
                    auto selected_indices_vec = VECTOR_COMPRESS<uint32_t, M8>(all_indices, mask, vl);
                    VECTOR_STORE<uint32_t, M8>(static_compress_indices, selected_indices_vec, count);
                    for (size_t k = 0; k < count && score_pair_count < MAX_SCORE_INDEX_PAIRS; k++) {
                        size_t j = static_compress_indices[k];
                        static_score_index_pairs[score_pair_count].score = scores[score_idx + j];
                        static_score_index_pairs[score_pair_count].index = i + j;
                        score_pair_count++;
                    }
                }
            }

            sort_by_score_descending(static_score_index_pairs, score_pair_count);

            // Pre-convert boxes and apply greedy suppression
            preconvert_boxes_to_corner_format(boxes, static_score_index_pairs, score_pair_count, batch, spatial_dimension, center_point_box, static_box_corners);
            result.count = apply_greedy_suppression(static_score_index_pairs, score_pair_count, static_box_corners, static_suppressed, batch, cls, max_output_boxes_per_class, iou_threshold, static_selected_indices, result.count);
        }
    }

    return result;
}
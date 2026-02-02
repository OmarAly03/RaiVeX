#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "../include/defs_c.h"

/* Maximum sizes for static memory allocation */
#define MAX_SPATIAL_DIMENSION 8192
#define MAX_SCORE_INDEX_PAIRS MAX_SPATIAL_DIMENSION
#define MAX_SELECTED_INDICES 4096

/* Static arrays for NMS operations (per batch/class processing) */
static float static_scores_arr[MAX_SCORE_INDEX_PAIRS];
static size_t static_indices_arr[MAX_SCORE_INDEX_PAIRS];
static float static_box_corners[MAX_SCORE_INDEX_PAIRS * 4];
static bool static_suppressed[MAX_SCORE_INDEX_PAIRS];
static uint32_t static_compress_indices[MAX_SPATIAL_DIMENSION];

/* Static output array */
static SelectedIndex static_selected_indices[MAX_SELECTED_INDICES];

/* Score-index pair structure for static allocation */
typedef struct {
    float score;
    size_t index;
} ScoreIndexPair;

static ScoreIndexPair static_score_index_pairs[MAX_SCORE_INDEX_PAIRS];

/* Comparison function for qsort - descending order by score */
static int compare_score_index_pairs(const void* a, const void* b) {
    const ScoreIndexPair* pair_a = (const ScoreIndexPair*)a;
    const ScoreIndexPair* pair_b = (const ScoreIndexPair*)b;
    
    if (pair_a->score > pair_b->score) return -1;
    if (pair_a->score < pair_b->score) return 1;
    return 0;
}

float compute_iou_rvv(const float* box1, const float* box2, int center_point_box) {
    float converted_box1[4], converted_box2[4];

    if (center_point_box == CENTER_FORMAT) {
        convert_box_format(box1, converted_box1, CENTER_FORMAT, CORNER_FORMAT);
        convert_box_format(box2, converted_box2, CENTER_FORMAT, CORNER_FORMAT);
        box1 = converted_box1;
        box2 = converted_box2;
    }

    size_t vl = 2;
    vfloat32m1_t b1_xy1 = __riscv_vle32_v_f32m1(box1, vl);
    vfloat32m1_t b1_xy2 = __riscv_vle32_v_f32m1(box1 + 2, vl);

    vfloat32m1_t b2_xy1 = __riscv_vle32_v_f32m1(box2, vl);
    vfloat32m1_t b2_xy2 = __riscv_vle32_v_f32m1(box2 + 2, vl);

    vfloat32m1_t inter_xy1 = __riscv_vfmax_vv_f32m1(b1_xy1, b2_xy1, vl);
    vfloat32m1_t inter_xy2 = __riscv_vfmin_vv_f32m1(b1_xy2, b2_xy2, vl);

    vfloat32m1_t inter_wh = __riscv_vfsub_vv_f32m1(inter_xy2, inter_xy1, vl);
    inter_wh = __riscv_vfmax_vf_f32m1(inter_wh, 0.0f, vl);

    float inter_w = __riscv_vfmv_f_s_f32m1_f32(__riscv_vslidedown_vx_f32m1(inter_wh, 1, vl));
    float inter_h = __riscv_vfmv_f_s_f32m1_f32(inter_wh);
    float inter_area = inter_w * inter_h;

    vfloat32m1_t b1_wh = __riscv_vfsub_vv_f32m1(b1_xy2, b1_xy1, vl);
    float area1 = __riscv_vfmv_f_s_f32m1_f32(b1_wh) * __riscv_vfmv_f_s_f32m1_f32(__riscv_vslidedown_vx_f32m1(b1_wh, 1, vl));

    vfloat32m1_t b2_wh = __riscv_vfsub_vv_f32m1(b2_xy2, b2_xy1, vl);
    float area2 = __riscv_vfmv_f_s_f32m1_f32(b2_wh) * __riscv_vfmv_f_s_f32m1_f32(__riscv_vslidedown_vx_f32m1(b2_wh, 1, vl));

    float union_area = area1 + area2 - inter_area;

    return union_area > 0 ? inter_area / union_area : 0;
}

/* Helper: Fast overlap check using separating axis test
   Returns true if boxes overlap at all, false if completely separated */
static inline bool can_boxes_overlap(const float* box1, const float* box2) {
    /* box format: [y1, x1, y2, x2] in corner format */
    /* Quick rejection: if boxes don't overlap at all, IoU = 0 */
    return !(box1[2] < box2[0] || box2[2] < box1[0] ||  /* no y overlap */
             box1[3] < box2[1] || box2[3] < box1[1]);   /* no x overlap */
}

/* Module: Pre-convert all candidate boxes to corner format for fast overlap checks */
static void preconvert_boxes_to_corner_format(
    const float* boxes,
    const ScoreIndexPair* score_index_pairs,
    size_t n,
    size_t batch, size_t spatial_dimension,
    int center_point_box,
    float* box_corners
) {
    size_t i;
    for (i = 0; i < n; i++) {
        size_t box_idx = score_index_pairs[i].index;
        const float* box = &boxes[batch * spatial_dimension * 4 + box_idx * 4];
        if (center_point_box == CENTER_FORMAT) {
            convert_box_format(box, &box_corners[i * 4], CENTER_FORMAT, CORNER_FORMAT);
        } else {
            memcpy(&box_corners[i * 4], box, 4 * sizeof(float));
        }
    }
}

/* Module: Sort score-index pairs by score in descending order */
static void sort_by_score_descending(ScoreIndexPair* score_index_pairs, size_t n) {
    qsort(score_index_pairs, n, sizeof(ScoreIndexPair), compare_score_index_pairs);
}

/* Module: Apply greedy NMS suppression with fast overlap rejection */
static size_t apply_greedy_suppression(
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
    size_t i, j;
    int64_t selected_count;
    size_t output_idx;
    size_t box_idx;
    const float* current_box;
    const float* other_box;
    float iou;

    if (n == 0) return current_selected_count;

    memset(suppressed, 0, n * sizeof(bool));
    selected_count = 0;
    output_idx = current_selected_count;

    for (i = 0; i < n && selected_count < max_output_boxes_per_class; i++) {
        if (suppressed[i]) continue;

        box_idx = score_index_pairs[i].index;
        if (output_idx < MAX_SELECTED_INDICES) {
            selected_indices[output_idx].batch_index = (int64_t)batch;
            selected_indices[output_idx].class_index = (int64_t)cls;
            selected_indices[output_idx].box_index = (int64_t)box_idx;
            output_idx++;
        }
        selected_count++;

        current_box = &box_corners[i * 4];

        for (j = i + 1; j < n; j++) {
            if (suppressed[j]) continue;

            other_box = &box_corners[j * 4];

            /* Fast rejection: skip IoU computation if boxes don't overlap */
            if (!can_boxes_overlap(current_box, other_box)) {
                continue;
            }

            iou = compute_iou_rvv(current_box, other_box, CORNER_FORMAT);
            if (iou > iou_threshold) {
                suppressed[j] = true;
            }
        }
    }

    return output_idx;
}

/* NMS implementation with RVV m1 */
NMSResult nms_e32m1(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
) {
    NMSResult result;
    size_t batch, cls, i, k;
    size_t score_pair_count;
    size_t vl;
    size_t score_idx;
    size_t count;
    size_t j;
    vfloat32m1_t vscores;
    vfloat32m1_t vthreshold;
    vbool32_t mask;
    vuint32m1_t all_indices;
    vuint32m1_t selected_indices_vec;

    result.indices = static_selected_indices;
    result.count = 0;

    if (max_output_boxes_per_class == 0) {
        return result;
    }

    for (batch = 0; batch < num_batches; batch++) {
        for (cls = 0; cls < num_classes; cls++) {
            score_pair_count = 0;

            for (i = 0; i < spatial_dimension; i += __riscv_vsetvlmax_e32m1()) {
                vl = __riscv_vsetvl_e32m1(spatial_dimension - i);
                score_idx = batch * num_classes * spatial_dimension + cls * spatial_dimension + i;

                vscores = __riscv_vle32_v_f32m1(&scores[score_idx], vl);
                vthreshold = __riscv_vfmv_v_f_f32m1(score_threshold, vl);
                mask = __riscv_vmfge_vv_f32m1_b32(vscores, vthreshold, vl);

                count = __riscv_vcpop_m_b32(mask, vl);
                if (count > 0) {
                    all_indices = __riscv_vid_v_u32m1(vl);
                    selected_indices_vec = __riscv_vcompress_vm_u32m1(all_indices, mask, vl);
                    __riscv_vse32_v_u32m1(static_compress_indices, selected_indices_vec, count);
                    for (k = 0; k < count && score_pair_count < MAX_SCORE_INDEX_PAIRS; k++) {
                        j = static_compress_indices[k];
                        static_score_index_pairs[score_pair_count].score = scores[score_idx + j];
                        static_score_index_pairs[score_pair_count].index = i + j;
                        score_pair_count++;
                    }
                }
            }

            sort_by_score_descending(static_score_index_pairs, score_pair_count);

            /* Pre-convert boxes and apply greedy suppression */
            preconvert_boxes_to_corner_format(boxes, static_score_index_pairs, score_pair_count, batch, spatial_dimension, center_point_box, static_box_corners);
            result.count = apply_greedy_suppression(static_score_index_pairs, score_pair_count, static_box_corners, static_suppressed, batch, cls, max_output_boxes_per_class, iou_threshold, static_selected_indices, result.count);
        }
    }

    return result;
}

/* NMS implementation with RVV m2 */
NMSResult nms_e32m2(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
) {
    NMSResult result;
    size_t batch, cls, i, k;
    size_t score_pair_count;
    size_t vl;
    size_t score_idx;
    size_t count;
    size_t j;
    vfloat32m2_t vscores;
    vfloat32m2_t vthreshold;
    vbool16_t mask;
    vuint32m2_t all_indices;
    vuint32m2_t selected_indices_vec;

    result.indices = static_selected_indices;
    result.count = 0;

    if (max_output_boxes_per_class == 0) {
        return result;
    }

    for (batch = 0; batch < num_batches; batch++) {
        for (cls = 0; cls < num_classes; cls++) {
            score_pair_count = 0;

            for (i = 0; i < spatial_dimension; i += __riscv_vsetvlmax_e32m2()) {
                vl = __riscv_vsetvl_e32m2(spatial_dimension - i);
                score_idx = batch * num_classes * spatial_dimension + cls * spatial_dimension + i;

                vscores = __riscv_vle32_v_f32m2(&scores[score_idx], vl);
                vthreshold = __riscv_vfmv_v_f_f32m2(score_threshold, vl);
                mask = __riscv_vmfge_vv_f32m2_b16(vscores, vthreshold, vl);

                count = __riscv_vcpop_m_b16(mask, vl);
                if (count > 0) {
                    all_indices = __riscv_vid_v_u32m2(vl);
                    selected_indices_vec = __riscv_vcompress_vm_u32m2(all_indices, mask, vl);
                    __riscv_vse32_v_u32m2(static_compress_indices, selected_indices_vec, count);
                    for (k = 0; k < count && score_pair_count < MAX_SCORE_INDEX_PAIRS; k++) {
                        j = static_compress_indices[k];
                        static_score_index_pairs[score_pair_count].score = scores[score_idx + j];
                        static_score_index_pairs[score_pair_count].index = i + j;
                        score_pair_count++;
                    }
                }
            }

            sort_by_score_descending(static_score_index_pairs, score_pair_count);

            /* Pre-convert boxes and apply greedy suppression */
            preconvert_boxes_to_corner_format(boxes, static_score_index_pairs, score_pair_count, batch, spatial_dimension, center_point_box, static_box_corners);
            result.count = apply_greedy_suppression(static_score_index_pairs, score_pair_count, static_box_corners, static_suppressed, batch, cls, max_output_boxes_per_class, iou_threshold, static_selected_indices, result.count);
        }
    }

    return result;
}

/* NMS implementation with RVV m4 */
NMSResult nms_e32m4(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
) {
    NMSResult result;
    size_t batch, cls, i, k;
    size_t score_pair_count;
    size_t vl;
    size_t score_idx;
    size_t count;
    size_t j;
    vfloat32m4_t vscores;
    vfloat32m4_t vthreshold;
    vbool8_t mask;
    vuint32m4_t all_indices;
    vuint32m4_t selected_indices_vec;

    result.indices = static_selected_indices;
    result.count = 0;

    if (max_output_boxes_per_class == 0) {
        return result;
    }

    for (batch = 0; batch < num_batches; batch++) {
        for (cls = 0; cls < num_classes; cls++) {
            score_pair_count = 0;

            for (i = 0; i < spatial_dimension; i += __riscv_vsetvlmax_e32m4()) {
                vl = __riscv_vsetvl_e32m4(spatial_dimension - i);
                score_idx = batch * num_classes * spatial_dimension + cls * spatial_dimension + i;

                vscores = __riscv_vle32_v_f32m4(&scores[score_idx], vl);
                vthreshold = __riscv_vfmv_v_f_f32m4(score_threshold, vl);
                mask = __riscv_vmfge_vv_f32m4_b8(vscores, vthreshold, vl);

                count = __riscv_vcpop_m_b8(mask, vl);
                if (count > 0) {
                    all_indices = __riscv_vid_v_u32m4(vl);
                    selected_indices_vec = __riscv_vcompress_vm_u32m4(all_indices, mask, vl);
                    __riscv_vse32_v_u32m4(static_compress_indices, selected_indices_vec, count);
                    for (k = 0; k < count && score_pair_count < MAX_SCORE_INDEX_PAIRS; k++) {
                        j = static_compress_indices[k];
                        static_score_index_pairs[score_pair_count].score = scores[score_idx + j];
                        static_score_index_pairs[score_pair_count].index = i + j;
                        score_pair_count++;
                    }
                }
            }

            sort_by_score_descending(static_score_index_pairs, score_pair_count);

            /* Pre-convert boxes and apply greedy suppression */
            preconvert_boxes_to_corner_format(boxes, static_score_index_pairs, score_pair_count, batch, spatial_dimension, center_point_box, static_box_corners);
            result.count = apply_greedy_suppression(static_score_index_pairs, score_pair_count, static_box_corners, static_suppressed, batch, cls, max_output_boxes_per_class, iou_threshold, static_selected_indices, result.count);
        }
    }

    return result;
}

/* NMS implementation with RVV m8 */
NMSResult nms_e32m8(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
) {
    NMSResult result;
    size_t batch, cls, i, k;
    size_t score_pair_count;
    size_t vl;
    size_t score_idx;
    size_t count;
    size_t j;
    vfloat32m8_t vscores;
    vfloat32m8_t vthreshold;
    vbool4_t mask;
    vuint32m8_t all_indices;
    vuint32m8_t selected_indices_vec;

    result.indices = static_selected_indices;
    result.count = 0;

    if (max_output_boxes_per_class == 0) {
        return result;
    }

    for (batch = 0; batch < num_batches; batch++) {
        for (cls = 0; cls < num_classes; cls++) {
            score_pair_count = 0;

            for (i = 0; i < spatial_dimension; i += __riscv_vsetvlmax_e32m8()) {
                vl = __riscv_vsetvl_e32m8(spatial_dimension - i);
                score_idx = batch * num_classes * spatial_dimension + cls * spatial_dimension + i;

                vscores = __riscv_vle32_v_f32m8(&scores[score_idx], vl);
                vthreshold = __riscv_vfmv_v_f_f32m8(score_threshold, vl);
                mask = __riscv_vmfge_vv_f32m8_b4(vscores, vthreshold, vl);

                count = __riscv_vcpop_m_b4(mask, vl);
                if (count > 0) {
                    all_indices = __riscv_vid_v_u32m8(vl);
                    selected_indices_vec = __riscv_vcompress_vm_u32m8(all_indices, mask, vl);
                    __riscv_vse32_v_u32m8(static_compress_indices, selected_indices_vec, count);
                    for (k = 0; k < count && score_pair_count < MAX_SCORE_INDEX_PAIRS; k++) {
                        j = static_compress_indices[k];
                        static_score_index_pairs[score_pair_count].score = scores[score_idx + j];
                        static_score_index_pairs[score_pair_count].index = i + j;
                        score_pair_count++;
                    }
                }
            }

            sort_by_score_descending(static_score_index_pairs, score_pair_count);

            /* Pre-convert boxes and apply greedy suppression */
            preconvert_boxes_to_corner_format(boxes, static_score_index_pairs, score_pair_count, batch, spatial_dimension, center_point_box, static_box_corners);
            result.count = apply_greedy_suppression(static_score_index_pairs, score_pair_count, static_box_corners, static_suppressed, batch, cls, max_output_boxes_per_class, iou_threshold, static_selected_indices, result.count);
        }
    }

    return result;
}

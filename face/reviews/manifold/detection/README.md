# Pointing’04 detection at zero nominal tilt

**Every image passed the detector confidence threshold. Box agreement declined with pan.** At nominal ±90°, the predicted center fell inside the annotation in 59 of 60 images, yet only one box reached intersection over union (IoU) of 0.5. The result cautions against using detector confidence alone to assess localization or assuming that all profile views fail detection.

| Absolute pan | Images | Score ≥ 0.5 | Accepted and center inside | Accepted and IoU ≥ 0.5 | Median IoU among accepted |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0° | 30 | 30 | 30 | 30 | 0.627 |
| 15° | 60 | 60 | 60 | 58 | 0.587 |
| 30° | 60 | 60 | 60 | 49 | 0.532 |
| 45° | 60 | 60 | 60 | 18 | 0.473 |
| 60° | 60 | 60 | 60 | 3 | 0.427 |
| 75° | 60 | 60 | 60 | 2 | 0.402 |
| 90° | 60 | 60 | 59 | 1 | 0.375 |
| All | 390 | 390 | 389 | 161 | 0.475 |

The [Pointing’04 database](http://crowley-coutaz.fr/Head%20Pose%20Image%20Database.html) provides two series per person, nominal pan and tilt, and labeled rectangles. We used both series of all 15 participants at zero tilt and all 13 signed pan values, pooling left and right. Each person contributes repeated measurements. The frontal duplicates in the separate Front directory were excluded.

The CPU detector was SCRFD 500M from InsightFace buffalo_sc. We resized 384×288 RGB images to 640×480, padded the bottom with zeros to 640×640 and applied (RGB − 127.5)/128. We decoded the highest-scoring proposal across strides 8, 16 and 32, mapped it back to image coordinates and clipped both rectangles to the image. Center containment uses the predicted box center inside the annotation. The [rate denominators](angles.csv) include all images at the corresponding pan. The detector and annotations may cover different parts of a face or head. These measurements cannot identify landmark quality, recognition accuracy or the cause of any failure on another dataset.

## Source and reproduction

N. Gourier, D. Hall and J. L. Crowley, [Estimating Face Orientation from Robust Detection of Salient Facial Features](http://crowley-coutaz.fr/jlc/papers/Pointing04-Gourier.pdf), Proceedings of Pointing 2004, ICPR International Workshop on Visual Observation of Deictic Gestures, Cambridge, UK.

The authors’ archive was retrieved over their published HTTP link. HTTPS hostname verification failed, and no authenticated upstream digest was available. The local SHA-256 below supports repeatability only. The [reader](../../../studies/pose_detection.py) checks the archive length and digest, validates image names, dimensions and matching rectangle records, and reads selected JPEG and text members in memory. No archive members were extracted to disk.

- Place the original 28,512,828-byte archive at `data/face-pose/headpose/HeadPoseImageDatabase.tar.gz`. Local SHA-256 `5629cb428f38c65ba0220f480ea53ba859f56fbfc5a34e7396a981f0485ed209`.
- Use the [same model archive](../../../studies/pose_fei.py) in `data/face-pose/buffalo_sc.zip`. Only the detector is loaded. The local run used ONNX Runtime 1.32.0, OpenCV 5.1.0 and NumPy 2.5.3.
- Run `python -m face.studies.pose_detection --output data/face-pose/headpose/recheck.csv` from the repository root. Existing aggregate results are protected against overwrite. [Synthetic checks](../../../tests/test_pose_detection.py)

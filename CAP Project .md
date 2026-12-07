# **Automated Visual Quality Inspection — Technical Approaches**

## **1\. Objective**

The proposed system aims to automatically inspect manufactured components/products for **surface defects, dimensional abnormalities, missing parts, scratches, dents, cracks, contamination and other manufacturing anomalies** using computer vision and machine learning.

The system should be capable of:

* Detecting whether a product is **Good / Defective**  
* Identifying the **type of defect**, where applicable  
* Localizing the defect on the product  
* Inspecting multiple surfaces of a component  
* Operating consistently under controlled industrial conditions

---

## **2\. Major Approaches**

There are two primary ML approaches being considered.

### **Approach 1 — Normal/Good Image Based Anomaly Detection**

Instead of explicitly training the model on every possible defect, the model is trained using **only defect-free ("good") products**.

**Training:**

Good Product Images

        ↓

Feature Extraction / Anomaly Model

        ↓

Model of "Normal Appearance"

During inspection:

New Product Image

        ↓

Compare with learned normal representation

        ↓

Anomaly Score

        ↓

Good / Defective

        ↓

Defect Location / Heatmap

This is useful when:

* Defects are rare  
* New/unknown defects may appear  
* It is difficult to collect examples of every possible defect  
* The product has a relatively consistent appearance

This approach is commonly referred to as **industrial anomaly detection**. MVTec's industrial anomaly-detection systems similarly learn from defect-free images and identify deviations from the learned normal appearance. [MVTec Software](https://www.mvtec.com/knowledge-base/technologies/deep-learning/methods/anomaly-detection?utm_source=chatgpt.com)

### **Existing Models**

Important models/techniques to investigate:

* **PatchCore**  
* **PaDiM**  
* **Autoencoders**  
* **CNN feature-based anomaly detection**  
* **DRAEM**  
* **FastFlow**

PatchCore and PaDiM are particularly relevant because they can work with a pretrained feature extractor and model the distribution of normal product images rather than requiring large numbers of defect examples. [GitHub](https://github.com/mtaha-ai/industrial-anomaly-detection?utm_source=chatgpt.com)

### **Expected Output**

Input Image

     ↓

Anomaly Detection

     ↓

Anomaly Score: 0.87

     ↓

Defective

     ↓

Defect Heatmap / Localization

The output can therefore contain:

* **Image-level anomaly score**  
* **Good/Defective classification**  
* **Pixel/region-level anomaly map**  
* **Estimated defect location**

---

# **3\. Approach 2 — Defect Classification / Object Detection**

The second approach is to explicitly define the defects that need to be detected.

For example:

Classes:

    0 → Good

    1 → Scratch

    2 → Crack

    3 → Dent

    4 → Surface Damage

    5 → Contamination

The model is then trained using images containing these known classes.

Possible models include:

* **YOLO**  
* **YOLOv8/YOLO11**  
* **Faster R-CNN**  
* **Mask R-CNN**  
* **RT-DETR**  
* Classification CNNs such as **ResNet/EfficientNet**

For localized defects, object detection or segmentation is preferable to simple image classification.

### **Expected Output**

Input Image

      ↓

Detection Model

      ↓

┌─────────────────────────┐

│ Defect: Scratch         │

│ Confidence: 94%         │

│ Location: x,y,w,h       │

└─────────────────────────┘

For segmentation:

Input Image

      ↓

Segmentation Model

      ↓

Defect Mask

      ↓

Exact defective pixels/region

---

# **4\. Hybrid Approach**

A potentially stronger production architecture is to combine both approaches.

               	 Product Image

                      		  ↓

             	 Pre-processing

                    		   ↓

     ┌────────────┴───────────┐

      ↓                        			          ↓

Anomaly Detection                        Defect Detector

 (unknown defects)                         (known defects)

            ↓                         		↓

           └────────┬─────────┘

                       	           ↓

                        Decision Engine

                      	          ↓

                        Good / Defective

                                 ↓

                     Defect Type \+ Location

**Why this is useful:**

A supervised detector can identify **known defects**, while anomaly detection can flag **previously unseen abnormalities**.

This is particularly relevant to manufacturing because it is unrealistic to assume that every possible future defect can be represented in the training dataset.

---

# **5\. Camera Configuration / Viewing Angles**

A major challenge identified in our pencil example is that **one camera cannot see the entire surface of a 3D object**.

For example:

         Camera

            ↓

       ┌─────────┐

       │ PENCIL  │  ← Visible surface

       └─────────┘

              ↑

        Hidden surface

A defect on the opposite side may therefore remain undetected.

### **Possible solutions**

#### **A. Multiple Cameras**

Use cameras positioned around the product.

         Camera 1

             ↓

       ┌───────────┐

Camera 2 → PRODUCT ← Camera 3

       └───────────┘

             ↑

          Camera 4

Each camera inspects a different surface.

#### **B. Product Rotation**

Use a controlled mechanical rotation mechanism.

Camera

  ↓

Product → Rotate 90°

  ↓

Capture → Rotate → Capture → Rotate → Capture

The system combines observations from multiple orientations.

#### **C. Camera \+ Conveyor/Rotating Fixture**

For production environments, the product can move through a controlled inspection station while cameras capture predefined views.

This provides:

* Repeatable positioning  
* Consistent camera distance  
* Consistent lighting  
* High inspection throughput

#### **D. 3D Inspection**

For geometrically complex components, **3D sensors/scanners** can be used instead of relying exclusively on 2D images.

MVTec's 3D-AD benchmark specifically investigates unsupervised anomaly detection using high-resolution industrial 3D scans. [MVTec Software](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad?utm_source=chatgpt.com)

---

# 

# **6\. Lighting and Image Acquisition**

The camera itself is only one part of the inspection system.

For small defects such as **scratches, dents and surface irregularities**, lighting can be as important as the ML model.

Important considerations:

* Controlled illumination  
* Fixed camera position  
* Fixed camera-to-object distance  
* Diffuse lighting  
* Ring lighting  
* Backlighting  
* Dark-field lighting for surface scratches  
* Polarization to reduce reflections  
* Consistent exposure

The objective is to make the defect visually distinguishable before the image reaches the ML model.

---

# **7\. Industry-Standard Inspection Concept**

Industrial inspection generally follows:

Product

   ↓

Controlled Positioning

   ↓

Controlled Lighting

   ↓

Image Acquisition

   ↓

Pre-processing

   ↓

AI / Computer Vision Model

   ↓

Defect Detection

   ↓

Localization / Classification

   ↓

Pass / Fail Decision

   ↓

Production Action

The final system is therefore **not just an AI model**. Camera configuration, optics, lighting, positioning, mechanical handling and decision logic are all part of the inspection system.

---

# **8\. Existing Industrial Benchmarks / Research**

### **MVTec AD**

One of the major benchmarks for industrial anomaly detection.

It contains **5,000+ high-resolution images**, covering 15 object and texture categories, with defect-free training images and anomalous test images. Pixel-level anomaly annotations are also provided. [MVTec Software](https://www.mvtec.com/research-teaching/datasets/mvtec-ad?utm_source=chatgpt.com)

### **MVTec AD 2**

A newer and more challenging benchmark containing **8,000+ high-resolution images** across eight industrial anomaly scenarios. It specifically introduces more challenging conditions such as lighting variations. [MVTec Software](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2?utm_source=chatgpt.com)

### **MVTec LOCO AD**

Important when the problem isn't simply a surface scratch.

It includes:

* Structural defects  
* Missing components  
* Incorrect positioning  
* Logical inconsistencies

This is relevant for checking whether a product is **assembled correctly**, not just whether its surface is damaged. [MVTec Software](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad?utm_source=chatgpt.com)

---

# **9\. Important Models to Evaluate**

| Model / Approach | Training Data | Detects Known Defects | Unknown Defects | Localization |
| ----- | ----- | ----- | ----- | ----- |
| YOLO | Defect-labelled images | ✓ | Limited | ✓ |
| Faster R-CNN | Defect-labelled images | ✓ | Limited | ✓ |
| Mask R-CNN | Defect-labelled images | ✓ | Limited | ✓✓ |
| Autoencoder | Good images | — | ✓ | ✓ |
| PaDiM | Good images | — | ✓ | ✓ |
| PatchCore | Good images | — | ✓ | ✓ |
| DRAEM | Primarily anomaly-focused | — | ✓ | ✓ |
| 3D Anomaly Detection | Good 3D scans | — | ✓ | ✓ |

**Key distinction:** YOLO-style detection asks *"Which known defect is present and where?"*, while PatchCore/PaDiM-style anomaly detection asks *"How different is this region from what a good product normally looks like?"* [GitHub](https://github.com/mtaha-ai/industrial-anomaly-detection?utm_source=chatgpt.com)

---

# **10\. Recommended System Architecture for the Project**

For the current research, the architecture can be kept modular:

                ┌─────────────────┐

                 │ Manufacturing                   │

                 │    Product                           │

                 └────────┬────────┘

                          ↓

                 Position / Fixture

                          ↓

                Multiple Cameras

                          ↓

               Controlled Lighting

                          ↓

                  Image Capture

                          ↓

                 Image Processing

                          ↓

             ┌─────────┴────────────┐

             ↓                        			 ↓

       Anomaly Model            		 Defect Model

       PatchCore/PaDiM            	YOLO/Segmentation

             ↓                        			 ↓

       Unknown defects            		Known defects

             └────────────┬─────────┘

                          		↓

                		 Decision Engine

                          		↓

             ┌────────────┴────────────┐

             ↓                        			         ↓

           PASS                      			      FAIL

                                    			        ↓

                             			 Defect Type \+ Location

                                      			        ↓

                             			 Production / QC Action

## 

## **11\. Key Findings**

1. **Training only on good images is a viable industrial approach**, particularly when defective samples are rare or constantly changing. [MVTec Software](https://www.mvtec.com/knowledge-base/technologies/deep-learning/methods/anomaly-detection?utm_source=chatgpt.com)  
2. **Supervised defect detection** is more appropriate when the defect types are already known and sufficient labelled data is available.  
3. **A hybrid system can cover both known and unknown defects.**  
4. **Camera positioning is a fundamental system-design problem**, not something that can always be solved by a better model.  
5. Multiple cameras, controlled rotation or 3D sensing can provide coverage of surfaces hidden from a single camera.  
6. **Lighting and mechanical positioning should be controlled before model development.**  
7. PatchCore and PaDiM are strong candidates for the **normal-image/anomaly-detection track**; YOLO-family models are candidates for the **known-defect detection track**. [GitHub](https://github.com/mtaha-ai/industrial-anomaly-detection?utm_source=chatgpt.com)  
8. Industrial benchmarks such as **MVTec AD, MVTec AD 2 and MVTec LOCO AD** can be used to study and benchmark the approaches before collecting a proprietary dataset. [MVTec Software](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2?utm_source=chatgpt.com)

### **Core takeaway**

> **The problem should be treated as an end-to-end industrial vision system rather than simply a model-training problem.** The final accuracy depends on the combination of **camera coverage \+ optics \+ lighting \+ positioning \+ data \+ model \+ decision logic**.

This is also the important connection to the **Azad Engineering/Boeing-type manufacturing problem** we discussed: when tolerances and defect sizes become extremely small, the inspection system has to control the physical acquisition process just as carefully as the AI model.


## Duality Drone Detection Challenge 

## _Competition Problem Statement_ 

Challenge Duration: 9 weeks Format: Online, team-based Evaluation Metric: mAP0.50, averaged across EO and IR modalities Simulation Tool: Duality AI Vibe Sim Tool documentation page and starting datasets 

## 1. Overview 

Unmanned aircraft — commonly referred to as drones — pose a growing challenge for airspace security, infrastructure protection, and military operations. Counter-Unmanned Aircraft Systems CUAS rely on sensor networks and automated detection algorithms to identify these threats in real time. The performance of these algorithms depends critically on the quality and diversity of the training data used to develop them. 

Drone types, tactics, and capabilities are constantly evolving. New form factors, flight behaviors, and threat profiles emerge faster than traditional data collection pipelines can keep pace with. Simulation offers a fast, efficient, and effective way to stay ahead of this curve — enabling detection systems to be trained against emerging threats before real-world examples are even available. 

Synthetic IR simulation is a rapidly developing field. The realism and real-world alignment of simulated thermal imagery continues to improve as physics models, material databases, and sensor characterization methods mature. By participating in this challenge, you are contributing to a cutting-edge effort to close the gap between synthetic and real thermal data — work that has direct implications for operational CUAS systems. 

This challenge is structured to build your skills progressively. The EO phase develops your intuition for sim-to-real data pipelines, pixels-on-target distributions, and simulation tuning — all of which directly prepare you to tackle the harder IR problem when it is introduced in Phase 2. 

You will be given a starting dataset for Phase 1 and Phase 2 to provide a baseline training. However, in order to win in this competition, you will need to analyze data gaps and generate new data on Falcon Vibe Sim to address those gaps. Changing weather conditions, pixel distributions, and background twins will make your data more robust and improve performance. 

This is a sim-to-real challenge. The gap between synthetic and real data is one of the central unsolved problems in applied machine learning, particularly for defense and aerospace applications. Success here requires more than model architecture choices; it demands thoughtful consideration of data quality. 

## 2. The Challenge 

Your goal is to train an object detection model capable of detecting drones in two imaging modalities: 

1. **Electro-Optical EO** : Standard color RGB imagery. 

2. **Infrared IR** : Thermal imagery, introduced in Phase 2 of the challenge. 

You will generate all training data yourself using Vibe Sim. Two EO simulation scenarios are provided — one set in a rural environment and one in an urban environment. A third IR simulation scenario is introduced at the start of Phase 2. Your final model will be evaluated against an unseen real-world dataset of both EO and IR images. 

Your model must detect the drone object (class 0. Clutter objects — birds and manned aircraft — may appear in your synthetic scenes and in real-world imagery, and your model should not falsely identify these as drones. How you handle clutter in your training pipeline is a strategic decision left to you. 

## 3. Timeline 

|Phase|Timeline|Focus|
|---|---|---|
|Phase 1 EO|Weeks 13|EO-only detection; learning<br>Vibe Sim|
|Phase 2 EO + IR|Weeks 49|IR scenario introduced;<br>multi-modal generalization|
|Final Submission|End of Week 9|Evaluated on unseen<br>real-world EO + IR data|



During Phase 1, teams will focus on the two EO scenarios, learning the Vibe Sim environment and building their initial data generation and training pipelines. At the start of Phase 2, the IR scenario and the IR reference dataset will be released, and teams will expand their pipelines to cover thermal imagery. 

## 4. Provided Resources 

## 4.1 Vibe Sim Access 

All registered teams will receive access to Duality AI's Vibe Sim platform. Vibe Sim is a cloud-based agentic simulation environment built on Falcon, Duality's physics-accurate digital twin engine. 

Vibe Sim allows you to generate labeled synthetic datasets by modifying simulated environments observed by configurable sensors. The VibeSim_CUAS scenario is provided as your starting point. 

Go to the Falcon documentation page for links and video instructions. 

## 4.2 Simulation Scenarios 

You will have access to three simulation scenarios: 

- Hackathon_RuralCUAS: A meadow-based environment with a fixed-base EO 

- (color) camera observing a drone. Available from Day 1. 

• Hackathon_UrbanCUAS_ChangingWeather: An urban environment with an EO (color) sensor and the ability to change the weather (weather may not be available day 1, but the scenario will be). Available from Day 1. 

• Hackathon_IR : A thermal imaging scenario released at the start of Phase 2 Week 4. 

Each scenario generates YOLO-format bounding box labels alongside color PNG images. The fixed-base sensor captures the drone at randomized positions within the camera frustum. You can modify nearly every aspect of the simulation to suit your data strategy. 

## 4.3 Real-World Reference Images 

To help you understand the domain you are targeting, two labeled reference datasets are provided for development purposes: 

• EO Reference Dataset: A subset of the IEEE Drone Dataset, containing real-world color images of drones in flight with YOLO-format bounding box annotations. 

• IR Reference Dataset: A set of real-world thermal images of drones captured by the Duality team, released at the start of Phase 2. Scenes include open sky, trees, and light environmental clutter. 

**Important: These reference images are provided for users to analyze and for use in the validation folder only. They may not be used as training data. The entire purpose of this challenge is to demonstrate model performance trained on synthetic data alone. Violation of this rule disqualifies the team.** 

You may use these reference images to: 

- Visually inspect what real drones look like across different ranges, orientations, and backgrounds. 

- Understand the real-world pixels-on-target distribution (see Section 5.2. 

- Evaluate your trained model locally and estimate its sim-to-real performance before final submission. 

## 5. Data Generation Strategy 

This section describes the key parameters and concepts in Vibe Sim that will shape the quality of your synthetic dataset. Thoughtful data generation is the central skill this challenge is designed to develop. 

## 5.1 Configurable Simulation Parameters 

Within Vibe Sim, you can control a wide range of scene and sensor parameters using natural language prompts to the built-in AI agent, or by editing the USD and Python files directly. The parameters below each include the corresponding sample prompt you can use with the agent. These prompts are confirmed to produce reliable results and apply equally to both the rural and urban EO scenarios. 

## **Sensor & Camera** 

- Altitude angle range (sensor pitch): controls how steeply the camera looks up toward the sky. This directly affects the background content visible in each image. ○ _**"Set the maximum altitude angle to 45.0 and minimum altitude angle to 10.0"**_ 

- Sensor position: place the fixed-base sensor at specific map locations using markers, or enable random location sampling across the environment for greater background diversity. 

   - _**"Capture data from various random map locations"**_ 

      - ignores marker locations and moves the camera randomly each capture. 

      - Recommended to trial with a reduced sample size 1020 images) 

- F-stop: controls depth of field blur (typical values: 1.4, 2, 2.8, 4, 5.6, 8, 11, 16, 22. _**○ "Change the fstop to 8.**_ 

- Film grain: intensity and texel size of synthetic film grain noise added to color 

- images. 

   - _**"Add film grain noise to RGB outputs"**_ 

   - film grain intensity range: 0.01.0; film grain texel size: 0.00.4. 

## **Drone Placement** 

- Vertical placement range: controls where in the image frame the drone appears vertically 0.0 to 1.0, normalized). 

   - _**"Set the Vertical Range Upper to .55 and the Vertical Range Lower to .45"**_ 

      - drone appears between 45% and 55% of the image height. 

   - _**"Make sure the drones are placed only in the upper 30% of the image"**_ 

- Horizontal placement range: controls where in the image frame the drone appears horizontally 0.0 to 1.0, normalized). 

   - _**"Set the Horizontal Range Upper to .75 and the Horizontal Range Lower to .65"**_ 

      - drone appears between 65% and 75% of the image width. 

- Drone rotation: randomized X, Y, Z rotation ranges control the aspect of the 

- drone visible in each capture. Configured by editing USD properties directly. 

## **Dataset Size and Distribution** 

- Sample size: the number of images to generate per run. 

   - _**"Set the number of dataset images to 150ˮ**_ 

- Pixels-on-target distribution: Uniform, Gaussian Normal, or Custom (see Section 5.2. 

   - _**"Change the pixels on target distribution to Gaussian"**_ 

      - options: Uniform, Custom, Normal/Gaussian. 

   - _**"Make sure the drones are less than 500 square pixels and uniformly distributed between 100 and 500 square pixels"**_ 

- Query current distribution settings: 

   - _**"What is the current pixels on target distribution?"**_ 

   - _**"What are the current properties of the Gaussian Distribution?"**_ 

      - returns current Mean and Standard Deviation. 

   - _**"What is the current sample size?"**_ 

   - _**"What is the current distribution?"**_ 

## **Clutter Objects** 

- Birds: a multi-bird twin that can be enabled to spawn in the sensor frustum alongside the drone 

   - _**"Enable birds"**_ 

- Manned aircraft: commercial and general aviation aircraft twins that can appear 

- as background objects. 

   - _**"Enable manned aircrafts"**_ 

Clutter objects are labeled in the simulation output with their own class IDs (birds: class 1, manned aircraft: class 2 but are not evaluated at scoring time. Their value lies in training your model to distinguish drones from visually similar flying objects. Including clutter in your training data can reduce false positives on real-world imagery where birds are common. Whether and how you use clutter is a strategic choice. 

## 5.2 Pixels on Target and Distribution Matching 

"Pixels on target" refers to the bounding box area (in pixels) that the drone occupies in a captured image. It is one of the most important factors in detection difficulty: a drone that is 2020 pixels is far harder to detect than one that is 200200 pixels. 

In real-world deployments, drones appear at a wide range of distances — and therefore a wide range of apparent sizes. If your synthetic training data only covers drones at a narrow range of sizes, your model may fail on the real-world evaluation data. 

Vibe Sim gives you direct control over the pixels-on-target distribution of your generated dataset: 

- Uniform distribution: equal representation of all drone sizes within a defined 

- range. 

- Gaussian Normal distribution: concentrates images around a mean size, with 

- a configurable standard deviation. 

- Custom distribution: match a target distribution derived from real-world data. 

The file ieee_pixels_on_target.npy is provided with the VibeSim_CUAS scenario files. This NumPy array encodes the pixels-on-target distribution observed in the IEEE Drone Dataset — i.e., the distribution of apparent drone sizes in real EO imagery. You can load this file directly into Vibe Sim as a custom distribution target, causing the simulation to generate images whose size distribution closely mirrors what is observed in the real world. 

The dataset_analysis.ipynb Jupyter notebook, included in the scenario, allows you to visualize the pixels-on-target distribution and other statistics for any dataset you generate. We recommend using it to verify your distribution before committing to a full-scale data collection run. 

## 5.3 IR Data Generation 

When designing your IR training data strategy, consider how the drone's thermal signature changes with viewing angle, distance, and background temperature — all of which can be varied through simulation parameters. 

## 5.4 Vibe Sim Documentation 

The following official documentation pages are essential references for working with Vibe Sim throughout this challenge: 

- Vibe Sim Overview — Full documentation of the Vibe Sim environment, file 

- browser, content area, chat pane, and toolbar. 

• — Vibe Sim Best Practices & Troubleshooting Tips for working with the AI agent reliably, debugging unexpected behavior, and resolving common issues 

## 6. Model Training 

You are free to choose any object detection architecture, training framework, and hyperparameter strategy. There are no restrictions on model type. Common starting points for small object detection include YOLOv8/v9/v11, RTDETR, and Faster RCNN, but the choice is entirely yours. 

Your model must accept images as input and output bounding box detections in standard format. You are responsible for all aspects of the training pipeline: data preparation, augmentation, training, and validation. 

For the final submission, you will run inference on a provided test image set DIFFERENT than the ones provided for validation and analysis) and submit detection results. Submission format details will be announced separately. 

There are no compute restrictions. You may use any cloud or local hardware available to your team. 

## 7. Evaluation 

## 7.1 Metric 

Final scores are computed using mean Average Precision at IoU threshold 0.50 (mAP0.50, separately for EO and IR modalities. Your final score is the average of the two: 

Final Score = (mAP0.50ₓₒ + mAP0.50 ᴵᴿ ) / 2 

Detection is evaluated for the drone class only (class 0. Birds, manned aircraft, and other objects in the evaluation imagery are not scored. 

## 7.2 Evaluation Dataset 

The evaluation dataset consists of real-world EO and IR images that are entirely unseen during the challenge. These images were not drawn from any publicly available dataset and have not been shown to competitors in any form. The evaluation dataset reflects realistic operational conditions including varied backgrounds, lighting, drone ranges, and aspect angles. 

This dataset is used exclusively for final scoring. It is separate from the reference images provided for development. 

## 8. Rules 

1. All training data must be generated using Vibe Sim. No other synthetic data or real-world data sources are permitted. 

2. The provided real-world reference images IEEE EO dataset and Duality IR dataset) may be used for analysis and local validation only. Using them as training data is a disqualifying violation. 

3. Pre-trained model weights are permitted (e.g., ImageNet-pretrained backbones), provided the pre-training did not include the evaluation dataset or the provided reference images. 

4. You may use any publicly available data augmentation techniques, including copy-paste augmentation, mosaic augmentation, or domain randomization applied to your synthetic images. 

5. Submission format and deadlines will be communicated separately through the challenge platform. 

## 9. Getting Started 

Recommended first steps once you have access: 

1. Go to the Falcon documentation page for this Hackathon 

2. Download the starter EO datasets. 

   - Rural dataset 

   - Urban dataset 

3. Watch the starter video that uses the CUAS_Hackathon_withTraining environment 

4. Test out the 2 simulations for the EO section of this hackathon (using what you learned from the video): 

   - Hackathon_UrbanCUAS_ChangingWeather 

   - Hackathon_RuralCUAS 

5. Using the starter datasets and any data you generated from the above scenarios, run a baseline training for your model. 

6. Analyze results and start making your model better! 

## 10. Key Concepts Glossary 

|Term|Definition|
|---|---|
|CUAS|Counter-Unmanned Aircraft System. A system designed<br>to detect, track, identify, and/or neutralize unmanned<br>aircraft threats.|
|EO Electro-Optical)|Standard color RGB imaging sensor. Captures reflected<br>visible light.|
|IR Infrared)|Thermal imaging sensor. Captures emitted heat radiation<br>from objects, producing grayscale or false-color thermal<br>images.|
|Sim-to-Real Gap|The performance difference a model experiences when<br>tested on real data after being trained only on synthetic<br>data. Closing this gap is the central challenge.|
|Pixels on Target|The bounding box area (width x height in pixels) that a<br>drone occupies in a captured image. A proxy for apparent<br>drone size and detection difficulty.|
|mAP0.50|Mean Average Precision at IoU threshold 0.50. The<br>standard object detection metric. Higher is better; 1.0 is<br>perfect.|
|USD / USDA|Universal Scene Description, the file format used by Vibe<br>Sim to define simulation scene contents. USDA is the<br>human-readable text variant.|
|Frustum|The pyramid-shaped volume of space visible to the<br>camera. Drone placement in Vibe Sim is defined relative<br>to this volume.|
|Fixed Pattern Noise|Repeating spatial noise patterns characteristic of real IR<br>sensors, modeled in the Vibe Sim IR pipeline.|




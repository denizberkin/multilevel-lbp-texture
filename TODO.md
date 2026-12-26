Person 1 – LBP algorithm

Main objective: Reproduce the multi-level LBP algorithm from the paper.

Tasks
- [x] Load and convert images to grayscale.
- [x] Implement ordinary LBP using a 3×3 neighborhood.
- [x] Implement the 8 different starting positions.
- [x] Generate 8 Level 1 LBP maps.
- [x] Generate 64 Level 2 LBP maps.
- [x] Check that the total is 73 representations.
- [x] Test the algorithm on sample images.
- [x] Save visual examples of the original image and its LBP maps.
Requirements
- Python
- NumPy
- OpenCV or Pillow
- Understanding of binary numbers and image neighborhoods

__________

Person 2 – Feature extraction

Main objective: Convert the LBP maps into numerical feature vectors.

Tasks
- [x] Receive the 73 maps from Person 1.
- [x] Calculate a 256-bin histogram for each map.
- [x] Extract mean and variance.
- [x] Implement contrast.
- [x] Generate 146-feature vectors (mean + variance).
- [x] Generate 219-feature vectors (mean + variance + contrast).
- [x] Implement the seven combinations of Original, Level 1, and Level 2.
- [x] Test the feature extraction on sample images.
- [x] Save feature vectors for Person 3.
Requirements
- Python
- NumPy
- Understanding of histograms, mean, variance, and contrast
- Understanding of feature vectors
Deliverables
- feature_extraction.py
- test_features.py
- Sample feature vectors
- Explanation of the statistical features for the report

__________

Person 3 – Dataset, classification and evaluation

Main objective: Train the classifier and reproduce the paper's experiments.

Tasks
- [x] Obtain and organize Brodatz, Vistex, and USPTex.
- [x] Prepare the image-loading and label-management functions.
- [x] Determine the training/testing split.
- [x] Implement LDA using scikit-learn.
- [x] Receive feature vectors from Person 2.
- [x] Train and test the classifier.
- [x] Run the 14 configurations on each dataset (42 experiments total).
- [x] Calculate classification accuracy.
- [x] Compare results with the paper.
- [x] Generate result tables and plots.
Requirements
- Python
- scikit-learn
- NumPy and Pandas
- Understanding of LDA, classification, training/testing, and accuracy
Deliverables
- data_loader.py
- classifier.py
- evaluation.py
- main.py
- Results tables and plots
- Explanation of the experimental setup and results for the report
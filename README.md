# Transfer Learning for Plant Disease Detection

This project explores the application of Transfer Learning using a pretrained **ResNet18** model to detect diseases in plants. The dataset used is the widely recognized **PlantVillage** dataset, which contains images of healthy and diseased plant leaves across multiple categories.

## Project Objectives
- Implement transfer learning using a pretrained ResNet18 backbone.
- Experiment with different optimizers: **Adam**, **SGD**, and **RMSprop**.
- Study the effect of freezing backbone layers and adding custom classifier heads with Dropout.
- Evaluate model performance using Accuracy, Confusion Matrix, and Training/Validation curves.

## Methodology
1. **Backbone**: ResNet18 (pretrained on ImageNet).
2. **Transfer Learning Strategy**: 
   - All layers in the ResNet backbone were frozen.
   - The final fully connected layer was replaced with a `Dropout(0.3)` layer followed by a `Linear` layer mapping to the number of classes.
3. **Regularization**: Weight decay (L2) of `1e-4` and Dropout of `0.3`.
4. **Data Splitting**: 80% Training, 10% Validation, 10% Testing.
5. **Preprocessing**: 
   - Random Resized Crop (224x224).
   - Random Horizontal Flip and Rotation (15°).
   - Normalization using ImageNet mean and standard deviation.

## Results Table
| Optimizer | Test Accuracy |
|-----------|---------------|
| Adam      | TBD           |
| SGD       | TBD           |
| RMSprop   | TBD           |

## Visualizations
The performance of each optimizer was recorded and compared:
- **Accuracy Comparison**: Shows the validation accuracy trend across epochs.
- **Loss Comparison**: Shows the cross-entropy loss reduction trend.
- **Confusion Matrix**: Detailed view of class-wise performance for the best model.
- **Sample Predictions**: Randomly selected test images with predicted vs actual labels.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the full experiment comparison:
   ```bash
   python experiments.py
   ```
3. Run a single high-quality training session with default settings:
   ```bash
   python main.py
   ```

## Repository Structure
- `data_loader.py`: Handles dataset loading, splitting, and augmentation.
- `model.py`: Defines the ResNet18 model architecture.
- `trainer.py`: Implementation of the training loop and evaluation.
- `visualize.py`: Script for generating plots and metrics.
- `experiments.py`: Comparative study across different optimizers.
- `main.py`: Main execution script.
- `results/`: Directory containing saved plots and model weights.

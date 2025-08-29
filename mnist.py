import tensorflow as tf
import numpy as np
import cv2
import time
import pygame
import sys
from pygame.locals import *

# Get MNIST data and cache it 
def get_mnist_data():
    mnist = tf.keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    return (x_train, y_train, x_test, y_test)

# Advanced CNN model for better accuracy
def create_advanced_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Reshape((28, 28, 1), input_shape=(28, 28)),
        
        # First conv block
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        # Second conv block
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        # Dense layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    
    return model

# Train model with MNIST data 
def train_model(x_train, y_train, x_test, y_test):
    # Normalize 
    x_train, x_test = x_train.astype('float32') / 255.0, x_test.astype('float32') / 255.0
    
    # Create model
    model = create_advanced_model()
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
    ]
    
    print("Training advanced model...")
    history = model.fit(x_train, y_train, epochs=20, 
                       validation_data=(x_test, y_test),
                       callbacks=callbacks, verbose=1)
    
    print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    
    return model

# Enhanced prediction with preprocessing
def enhanced_predict(model, img):
    # Preprocess image - ensure white digit on black background
    if np.mean(img) > 127:  # If image is mostly white, invert it
        img = cv2.bitwise_not(img)
    
    img = img.astype('float32') / 255.0
    
    # Center the digit by calculating center of mass
    try:
        moments = cv2.moments(img)
        cx = int(moments['m10'] / moments['m00']) if moments['m00'] != 0 else 14
        cy = int(moments['m01'] / moments['m00']) if moments['m00'] != 0 else 14
        
        # Create translation matrix to center the digit
        tx = 14 - cx
        ty = 14 - cy
        M = np.float32([[1, 0, tx], [0, 1, ty]])
        img = cv2.warpAffine(img, M, (28, 28))
    except:
        pass
    
    # Prepare for prediction
    img = np.expand_dims(img, axis=0)
    
    # Predict
    predictions = model.predict(img, verbose=0)[0]
    
    # Get top prediction
    index = np.argmax(predictions)
    confidence = predictions[index]
    
    return str(index), confidence

# Webcam mode
def webcam_mode(model):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    cv2.namedWindow('Digit Recognizer - Webcam Mode')
    
    # Create trackbars
    cv2.createTrackbar('Threshold', 'Digit Recognizer - Webcam Mode', 120, 255, lambda x: None)
    cv2.createTrackbar('Blur', 'Digit Recognizer - Webcam Mode', 5, 15, lambda x: None)
    
    # State variables
    inference_mode = False
    last_prediction = "None"
    last_confidence = 0.0
    
    print("Webcam Mode: Press SPACE to toggle recognition, Q to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Flip frame for mirror effect (more intuitive)
        frame = cv2.flip(frame, 1)
        display = frame.copy()
        
        # Get current trackbar values
        threshold_val = cv2.getTrackbarPos('Threshold', 'Digit Recognizer - Webcam Mode')
        blur_val = cv2.getTrackbarPos('Blur', 'Digit Recognizer - Webcam Mode')
        blur_val = blur_val if blur_val % 2 == 1 else blur_val + 1
        
        # Draw the green detection box
        h, w = frame.shape[:2]
        box_size = 200
        x1 = (w - box_size) // 2
        y1 = (h - box_size) // 2
        x2 = x1 + box_size
        y2 = y1 + box_size
        
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
        
        # Add instruction text
        cv2.putText(display, "SPACE: Toggle Recognition", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, "Q: Quit to Mode Selection", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if inference_mode:
            # Process frame for inference
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if blur_val > 0:
                gray = cv2.GaussianBlur(gray, (blur_val, blur_val), 0)
            
            _, thresh = cv2.threshold(gray, threshold_val, 255, cv2.THRESH_BINARY_INV)
            
            # Extract the ROI
            roi = thresh[y1:y2, x1:x2]
            
            if roi.size > 0:
                # Resize and predict
                roi_resized = cv2.resize(roi, (28, 28))
                last_prediction, last_confidence = enhanced_predict(model, roi_resized)
                
                # Show processed image
                roi_display = cv2.resize(roi, (150, 150))
                roi_display = cv2.cvtColor(roi_display, cv2.COLOR_GRAY2BGR)
                display[10:160, w-160:w-10] = roi_display
            
            # Display prediction
            cv2.putText(display, f"Prediction: {last_prediction}", (10, h-60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
            cv2.putText(display, f"Confidence: {last_confidence*100:.1f}%", (10, h-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(display, "RECOGNITION ACTIVE", (w-250, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(display, "RECOGNITION INACTIVE", (w-250, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show the display
        cv2.imshow('Digit Recognizer - Webcam Mode', display)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            inference_mode = not inference_mode
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

# PyGame drawing pad mode
def drawing_pad_mode(model):
    # Initialize Pygame
    pygame.init()
    
    # Constants
    WIDTH, HEIGHT = 800, 600
    DRAW_AREA_SIZE = 400
    DRAW_AREA_X = (WIDTH - DRAW_AREA_SIZE) // 2
    DRAW_AREA_Y = (HEIGHT - DRAW_AREA_SIZE) // 2
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    RED = (255, 0, 0)
    GREEN = (0, 255, 0)
    BLUE = (0, 0, 255)
    GRAY = (200, 200, 200)
    
    # Set up the display
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption('Digit Recognizer - Drawing Pad Mode')
    
    # Drawing surface
    drawing_surface = pygame.Surface((DRAW_AREA_SIZE, DRAW_AREA_SIZE))
    drawing_surface.fill(BLACK)
    
    # Font
    font = pygame.font.SysFont('Arial', 32)
    small_font = pygame.font.SysFont('Arial', 24)
    
    # Variables
    drawing = False
    last_pos = None
    brush_size = 20
    prediction = "Draw a digit"
    confidence = 0.0
    last_prediction_time = 0
    
    # Main loop
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
                
            elif event.type == KEYDOWN:
                if event.key == K_c:  # Clear canvas
                    drawing_surface.fill(BLACK)
                    prediction = "Draw a digit"
                    confidence = 0.0
                elif event.key == K_q:  # Quit to mode selection
                    running = False
                elif event.key == K_UP:  # Increase brush size
                    brush_size = min(brush_size + 2, 40)
                elif event.key == K_DOWN:  # Decrease brush size
                    brush_size = max(brush_size - 2, 4)
                    
            elif event.type == MOUSEBUTTONDOWN:
                if event.button == 1:  # Left mouse button
                    drawing = True
                    pos = pygame.mouse.get_pos()
                    # Check if click is within drawing area
                    if (DRAW_AREA_X <= pos[0] <= DRAW_AREA_X + DRAW_AREA_SIZE and 
                        DRAW_AREA_Y <= pos[1] <= DRAW_AREA_Y + DRAW_AREA_SIZE):
                        last_pos = (pos[0] - DRAW_AREA_X, pos[1] - DRAW_AREA_Y)
                        
            elif event.type == MOUSEBUTTONUP:
                if event.button == 1:  # Left mouse button
                    drawing = False
                    last_pos = None
                    
            elif event.type == MOUSEMOTION:
                if drawing:
                    pos = pygame.mouse.get_pos()
                    # Check if movement is within drawing area
                    if (DRAW_AREA_X <= pos[0] <= DRAW_AREA_X + DRAW_AREA_SIZE and 
                        DRAW_AREA_Y <= pos[1] <= DRAW_AREA_Y + DRAW_AREA_SIZE):
                        current_pos = (pos[0] - DRAW_AREA_X, pos[1] - DRAW_AREA_Y)
                        if last_pos:
                            pygame.draw.line(drawing_surface, WHITE, last_pos, current_pos, brush_size)
                        last_pos = current_pos
        
        # Clear screen
        screen.fill(GRAY)
        
        # Draw the drawing area border
        pygame.draw.rect(screen, BLACK, (DRAW_AREA_X - 2, DRAW_AREA_Y - 2, 
                                        DRAW_AREA_SIZE + 4, DRAW_AREA_SIZE + 4), 2)
        
        # Display the drawing surface
        screen.blit(drawing_surface, (DRAW_AREA_X, DRAW_AREA_Y))
        
        # Predict digit periodically
        current_time = time.time()
        if current_time - last_prediction_time > 0.5:  # Predict every 0.5 seconds
            # Convert drawing surface to numpy array
            drawing_array = pygame.surfarray.array3d(drawing_surface)
            drawing_array = np.transpose(drawing_array, (1, 0, 2))  # Fix dimensions
            gray = cv2.cvtColor(drawing_array, cv2.COLOR_RGB2GRAY)
            
            # Resize to 28x28 for the model
            resized = cv2.resize(gray, (28, 28))
            
            # Predict
            if np.any(resized < 255):  # Only predict if something is drawn
                prediction, confidence = enhanced_predict(model, resized)
            else:
                prediction = "Draw a digit"
                confidence = 0.0
                
            last_prediction_time = current_time
        
        # Display prediction
        prediction_text = font.render(f"Prediction: {prediction}", True, BLUE)
        confidence_text = font.render(f"Confidence: {confidence*100:.1f}%", True, BLUE)
        screen.blit(prediction_text, (50, 50))
        screen.blit(confidence_text, (50, 90))
        
        # Display instructions
        instructions = [
            "Instructions:",
            "Draw a digit in the black box",
            "C: Clear drawing",
            "UP/DOWN: Change brush size",
            "Q: Quit to Mode Selection"
        ]
        
        for i, text in enumerate(instructions):
            instr_text = small_font.render(text, True, BLACK)
            screen.blit(instr_text, (50, HEIGHT - 150 + i * 30))
        
        # Display brush size
        brush_text = small_font.render(f"Brush Size: {brush_size}", True, BLACK)
        screen.blit(brush_text, (WIDTH - 200, HEIGHT - 50))
        
        # Update display
        pygame.display.flip()
    
    pygame.quit()

# Mode selection
def select_mode(model):
    while True:
        print("\n" + "="*50)
        print("DIGIT RECOGNIZER - SELECT MODE")
        print("="*50)
        print("1. Webcam Mode - Show digits to your camera")
        print("2. Drawing Pad Mode - Draw digits with mouse")
        print("3. Exit")
        
        choice = input("Enter your choice (1-3): ").strip()
        
        if choice == "1":
            webcam_mode(model)
        elif choice == "2":
            drawing_pad_mode(model)
        elif choice == "3":
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please try again.")

# Main function 
def main():
    model = None
    model_path = 'advanced_digit_model.keras'
    
    try:
        model = tf.keras.models.load_model(model_path)
        print('Loaded saved advanced model.')
    except:
        print("Getting MNIST data...")
        (x_train, y_train, x_test, y_test) = get_mnist_data()
        print("Training advanced model (this may take a while)...")
        model = train_model(x_train, y_train, x_test, y_test)
        print("Saving model...")
        model.save(model_path)
        print("Advanced model trained and saved!")
    
    print("Starting digit recognizer...")
    select_mode(model)

if __name__ == '__main__':
    main()
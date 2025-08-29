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

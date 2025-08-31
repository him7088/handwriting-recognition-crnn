# predict.py
import torch
import argparse
from PIL import Image
import matplotlib.pyplot as plt # Optional for displaying image
import time # To measure correction time

# Import local modules
from model import CRNN
# Import both decoding functions from utils
from utils import preprocess_image, ctc_greedy_decode, ctc_beam_search_decode, num_classes, CHARSET # Import necessary functions/variables

# Import correction libraries
try:
    from spellchecker import SpellChecker
    spell_checker_available = True
except ImportError:
    print("Warning: 'pyspellchecker' not installed. Skipping spell correction.")
    print("Install it using: pip install pyspellchecker")
    spell_checker_available = False

try:
    import language_tool_python
    language_tool_available = True
     # Check for Java explicitly during initialization later
except ImportError:
    print("Warning: 'language_tool_python' not installed. Skipping grammar correction.")
    print("Install it using: pip install language_tool_python")
    language_tool_available = False
except Exception as e:
    # Catch other potential issues like Java not found early, though init is better
    print(f"Warning: Error importing language_tool_python: {e}. Skipping grammar correction.")
    print("Ensure Java Runtime Environment (JRE) is installed and accessible.")
    language_tool_available = False


def correct_text(text, spell_checker, grammar_tool):
    """Applies spelling and grammar correction."""
    corrected_text = text
    spell_corrected_text = text # Initialize with original in case of errors

    # 1. Spelling Correction
    if spell_checker:
        try:
            start_time = time.time()
            words = text.split()
            # Find potentially misspelled words
            misspelled = spell_checker.unknown(words)
            # Generate corrections (simple: take the first suggestion)
            corrected_words = []
            for word in words:
                if word in misspelled:
                    # Get the one `most likely` answer
                    correction = spell_checker.correction(word)
                    # Ensure correction is not None before adding
                    corrected_words.append(correction if correction else word)
                else:
                    corrected_words.append(word)
            spell_corrected_text = " ".join(corrected_words)
            print(f"  - Spell check took: {time.time() - start_time:.2f}s")
            corrected_text = spell_corrected_text # Update text for grammar check
        except Exception as e:
            print(f"  - Error during spell check: {e}")
            # Continue with the original text for grammar check if spell check fails
            spell_corrected_text = f"[Spell Check Error: {text}]" # Indicate error

    # 2. Grammar Correction
    grammar_corrected_text = spell_corrected_text # Initialize with spell-checked text
    if grammar_tool:
        try:
            start_time = time.time()
            # Use the grammar tool to correct the (potentially spell-corrected) text
            grammar_corrected_text = grammar_tool.correct(corrected_text)
            print(f"  - Grammar check took: {time.time() - start_time:.2f}s")
        except Exception as e:
            print(f"  - Error during grammar check: {e}")
            # Return the spell-corrected text if grammar check fails
            grammar_corrected_text = f"[Grammar Check Error: {corrected_text}]" # Indicate error

    return spell_corrected_text, grammar_corrected_text


def predict(args):
    """Loads a trained model and predicts text from a single image."""

    # --- Device Setup ---
    # Prioritize CUDA if available, then MPS, then CPU
    #if torch.cuda.is_available() and not args.force_cpu:
    #    device = torch.device("cuda")
    #    print("Using CUDA device for prediction.")
    if torch.backends.mps.is_available() and not args.force_cpu:
        device = torch.device("mps")
        print("Using MPS device for prediction.")
    else:
        device = torch.device("cpu")
        print("Using CPU device for prediction.")


    # --- Initialize Correction Tools ---
    spell_checker = None
    grammar_tool = None

    if not args.skip_correction:
        if spell_checker_available:
            print("Initializing Spell Checker...")
            try:
                 spell_checker = SpellChecker()
                 print("Spell Checker initialized.")
            except Exception as e:
                 print(f"Error initializing Spell Checker: {e}")
                 spell_checker = None # Ensure it's None if init fails

        if language_tool_available:
            print("Initializing Grammar Tool (requires Java)...")
            try:
                # Specify language (e.g., 'en-US', 'en-GB')
                grammar_tool = language_tool_python.LanguageTool('en-US')
                # Perform a dummy check to ensure Java connection works
                _ = grammar_tool.correct("This is a test.")
                print("Grammar Tool initialized successfully.")
            except Exception as e:
                # Catch Java errors or other initialization issues
                print(f"Error initializing Grammar Tool: {e}")
                print("Ensure Java Runtime Environment (JRE) is installed and accessible.")
                print("You can try installing with Homebrew: brew install openjdk")
                grammar_tool = None # Ensure it's None if init fails
    else:
        print("Skipping correction tool initialization.")


    # --- Load Model ---
    print(f"Loading model checkpoint from: {args.model_path}")
    try:
        model = CRNN(
            img_height=args.img_height,
            img_width=args.img_width,
            num_classes=num_classes,
            rnn_hidden_size=args.rnn_hidden,
            rnn_layers=args.rnn_layers,
            dropout=0 # Dropout should typically be 0 during inference
        )
        # Load the state_dict
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        model.to(device)
        model.eval() # Set model to evaluation mode
        print("Model loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Model checkpoint not found at {args.model_path}")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Ensure model architecture args (--rnn_hidden, --rnn_layers) match the saved model.")
        return

    # --- Preprocess Image ---
    print(f"Preprocessing image: {args.image_path}")
    input_tensor = preprocess_image(
        args.image_path,
        img_height=args.img_height,
        img_width=args.img_width
    )

    if input_tensor is None:
        print("Failed to preprocess image.")
        return

    input_tensor = input_tensor.unsqueeze(0).to(device) # Add batch dimension and move to device

    # --- Perform Inference ---
    print("Performing inference...")
    with torch.no_grad():
        log_probs = model(input_tensor) # Output shape: (SeqLen, N, NumClasses)

    # Calculate input lengths (SeqLen for each item in batch, which is 1 here)
    input_lengths = torch.full(size=(log_probs.size(1),), fill_value=log_probs.size(0), dtype=torch.long)


    # --- Decode Output ---
    print(f"Decoding prediction using {args.decoding_method} decoding...")
    raw_predicted_text = "Decoding failed"

    if args.decoding_method == 'greedy':
        decoded_texts = ctc_greedy_decode(log_probs, input_lengths)
        raw_predicted_text = decoded_texts[0] if decoded_texts else "Decoding failed (Greedy)"
    elif args.decoding_method == 'beam_search':
        # Beam search decoding
        decoded_texts = ctc_beam_search_decode(log_probs, input_lengths, beam_width=args.beam_size)
        raw_predicted_text = decoded_texts[0] if decoded_texts else "Decoding failed (Beam Search)"
    else:
        print(f"Error: Unknown decoding method '{args.decoding_method}'. Using greedy.")
        decoded_texts = ctc_greedy_decode(log_probs, input_lengths)
        raw_predicted_text = decoded_texts[0] if decoded_texts else "Decoding failed (Fallback Greedy)"


    print("-" * 30)
    print(f"Raw Predicted Text : '{raw_predicted_text}'")
    print("-" * 30)

    # --- Apply Corrections ---
    final_text = raw_predicted_text
    if not args.skip_correction and raw_predicted_text != "Decoding failed" and not raw_predicted_text.startswith("Decoding failed"):
        print("Applying corrections...")
        spell_corrected, grammar_corrected = correct_text(raw_predicted_text, spell_checker, grammar_tool)

        # Only print corrected versions if they differ from the raw prediction or previous step
        if spell_corrected != raw_predicted_text and "[Spell Check Error:" not in spell_corrected :
             print(f"Spell Corrected    : '{spell_corrected}'")
        elif "[Spell Check Error:" in spell_corrected:
             print(f"Spell Corrected    : {spell_corrected}") # Show error message

        final_text = grammar_corrected # Use grammar corrected as final if available
        if grammar_corrected != spell_corrected and "[Grammar Check Error:" not in grammar_corrected:
             print(f"Grammar Corrected  : '{grammar_corrected}'")
        elif "[Grammar Check Error:" in grammar_corrected:
             print(f"Grammar Corrected  : {grammar_corrected}") # Show error message

        print("-" * 30)
        print(f"Final Output Text  : '{final_text}'")
        print("-" * 30)
    elif args.skip_correction:
         print("Correction skipped by user.")
    else:
         print("Correction skipped due to decoding failure.")


    # --- Optional: Display Image and Prediction ---
    if args.show_image:
        try:
            img = Image.open(args.image_path)
            plt.figure(figsize=(10, 3))
            plt.imshow(img, cmap='gray')
            # Show final corrected text in title
            display_title = f"Prediction: '{final_text}'"
            # Only show raw prediction if it was different and decoding didn't fail
            if final_text != raw_predicted_text and not raw_predicted_text.startswith("Decoding failed"):
                display_title += f" (Raw: '{raw_predicted_text}')"
            plt.title(display_title)
            plt.axis('off')
            plt.show()


        except Exception as e:
            print(f"Could not display image: {e}")
        
    return final_text 

def predict_from_web(image_path, model_path="saved_models/best_model_acc.pth"):
    class Args:
        def __init__(self):
            self.image_path = image_path
            self.model_path = model_path
            self.img_height = 64
            self.img_width = 320
            self.rnn_hidden = 256
            self.rnn_layers = 2
            self.decoding_method = 'beam_search'
            self.beam_size = 10
            self.skip_correction = False
            self.force_cpu = False
            self.show_image = False

    args = Args()
    return predict(args)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict handwriting from an image using a trained CRNN model and apply corrections.")

    # Required args
    parser.add_argument('--image_path', type=str, required=True, help='Path to the input image file.')
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model checkpoint (.pth file).')

    # Args to match model architecture (should match training)
    parser.add_argument('--img_height', type=int, default=64, help='Image height used during training.')
    parser.add_argument('--img_width', type=int, default=320, help='Image width used during training.') # Match train default
    parser.add_argument('--rnn_hidden', type=int, default=256, help='RNN hidden size used during training.') # Match train default
    parser.add_argument('--rnn_layers', type=int, default=2, help='Number of RNN layers used during training.') # Match train default

    # Decoding args
    parser.add_argument('--decoding_method', type=str, default='beam_search', choices=['greedy', 'beam_search'], help='Decoding method to use (greedy or beam_search).')
    parser.add_argument('--beam_size', type=int, default=10, help='Beam size for beam search decoding.')


    # Other args
    parser.add_argument('--force_cpu', action='store_true', help='Force use CPU even if MPS/CUDA is available.')
    parser.add_argument('--show_image', action='store_true', help='Display the image with the prediction.')
    parser.add_argument('--skip_correction', action='store_true', help='Skip the spelling and grammar correction steps.')


    args = parser.parse_args()

    # Validate charset consistency (optional check)
    # print(f"Using character set: '{CHARSET}'") # Already in utils
    # print(f"Number of classes (incl. blank): {num_classes}") # Already in utils

    predict(args)


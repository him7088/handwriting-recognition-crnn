import torch
from model import CRNN
from utils import num_classes
from torchview import draw_graph

# Configuration (match your model setup)
IMG_HEIGHT = 64
IMG_WIDTH = 320
RNN_HIDDEN = 256
RNN_LAYERS = 2

# Instantiate your CRNN model
model = CRNN(
    img_height=IMG_HEIGHT,
    img_width=IMG_WIDTH,
    num_classes=num_classes,
    rnn_hidden_size=RNN_HIDDEN,
    rnn_layers=RNN_LAYERS,
    dropout=0.3
)

# Dummy input (batch_size=1, channels=1, height, width)
dummy_input = torch.zeros(1, 1, IMG_HEIGHT, IMG_WIDTH)

# Generate the graph
graph = draw_graph(
    model,
    input_data=dummy_input,
    expand_nested=True,
    roll=True,
    depth=2,
    
)
graph.visual_graph.attr(rankdir='LR')
# Save as PDF
graph.visual_graph.render(
    filename="crnn_torchview",
    format="pdf",
    directory=".",
    cleanup=True
)

print("CRNN architecture diagram saved as 'crnn_torchview.pdf'")
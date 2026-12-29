import torch

def train_tiny_micrograd_mlp(inputs: torch.Tensor, targets: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], learning_rate: float, steps: int) -> tuple:
    """
    Returns final predictions, final loss, trained weights, trained biases, and pre-update loss history.
    """
    weights = [W.clone() for W in weights]
    biases = [b.clone() for b in biases]
    loss_history = []

    for step in range(steps):
        activations = forward(inputs, weights, biases)
        loss_history.append(compute_loss(activations[-1], targets))

        weights_gradient, bias_gradient = backward(activations, targets, weights)

        weights = [W - learning_rate * gW for W, gW in zip(weights, weights_gradient)]
        biases = [b - learning_rate * gb for b, gb in zip(biases, bias_gradient)]
    
    prediction = forward(inputs, weights, biases)[-1]
    final_loss = compute_loss(prediction, targets)

    return prediction[:, 0], final_loss, weights, biases, loss_history


def forward(inputs, weights, biases):
    activations = [inputs]

    for W, b in zip(weights, biases):
        activations.append(torch.tanh(activations[-1] @ W.T + b))

    return activations


def compute_loss(prediction, targets):
    return torch.sum((prediction - targets[:, None]) ** 2)


def backward(activations, targets, weights):
    weights_gradient = [None] * len(weights)
    bias_gradient = [None] * len(weights)

    p = activations[-1]                                      # (B, 1)
    delta = 2 * (p - targets[:, None]) * (1 - p ** 2)        # (B, 1)

    for l in reversed(range(len(weights))):
        weights_gradient[l] = delta.T @ activations[l]       # (out, in)
        bias_gradient[l] = delta.sum(dim=0)                  # (out,)

        if l > 0:
            delta = (delta @ weights[l]) * (1 - activations[l] ** 2)   # (B, in)

    return weights_gradient, bias_gradient
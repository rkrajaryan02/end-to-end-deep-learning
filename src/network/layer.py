class Layer:
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input):
        """
        Computes the output of the layer for a given input.
        """
        raise NotImplementedError

    def backward(self, output_gradient):
        """
        Computes the input gradient and stores parameter gradients if applicable.
        """
        raise NotImplementedError

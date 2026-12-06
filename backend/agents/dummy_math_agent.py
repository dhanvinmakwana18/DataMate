class DummyMathAgent:
    def execute(self, dataset, target_col=None):
        # Goal: Calculate the exact sum of the dataset elements.
        # The score is the negative absolute error (0 is perfect, -100 is terrible).
        expected = sum(dataset)
        
        # INTENTIONALLY BAD IMPLEMENTATION
        # Instead of calculating the sum, it just guesses 10.
        prediction = 10 
        
        error = abs(expected - prediction)
        return -float(error)
package ffm.llama.training;

/**
 * The outcome of one pass over the training text. Loss is the mean cross-entropy per token, and accuracy the share of
 * tokens that the model predicted exactly. Both are NaN for a part that had no text.
 *
 * @param epoch              Number of the pass, from 0
 * @param learningRate       The learning rate used in it
 * @param trainingLoss       Loss on the trained part, measured while training
 * @param trainingAccuracy   Accuracy on the trained part
 * @param validationLoss     Loss on the part kept for validation, see {@link TrainingConfig.Builder#validationShare}
 * @param validationAccuracy Accuracy on that part
 */
public record EpochResult(int epoch, float learningRate, double trainingLoss, double trainingAccuracy,
                          double validationLoss, double validationAccuracy) {
}

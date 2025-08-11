import numpy as np


def misclassification_error(y_true: np.ndarray, y_pred: np.ndarray, normalize: bool = True) -> float:
    """
    Calculate misclassification loss

    Parameters
    ----------
    y_true: ndarray of shape (n_samples, )
        True response values
    y_pred: ndarray of shape (n_samples, )
        Predicted response values
    normalize: bool, default = True
        Normalize by number of samples or not

    Returns
    -------
    Misclassification of given predictions
    """
    
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must be in the same shape")
    
    num_misclassified = np.sum(y_true != y_pred)
    if normalize:
        return num_misclassified / y_true.shape[0]
    return num_misclassified



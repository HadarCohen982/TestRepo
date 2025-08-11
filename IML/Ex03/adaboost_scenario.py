import numpy as np
from typing import Tuple
from utils import *
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from adaboost import AdaBoost
from decision_stump import DecisionStump


def generate_data(n: int, noise_ratio: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a dataset in R^2 of specified size

    Parameters
    ----------
    n: int
        Number of samples to generate

    noise_ratio: float
        Ratio of labels to invert

    Returns
    -------
    X: np.ndarray of shape (n_samples,2)
        Design matrix of samples

    y: np.ndarray of shape (n_samples,)
        Labels of samples
    """
    '''
    generate samples X with shape: (num_samples, 2) and labels y with shape (num_samples).
    num_samples: the number of samples to generate
    noise_ratio: invert the label for this ratio of the samples
    '''
    X, y = np.random.rand(n, 2) * 2 - 1, np.ones(n)
    y[np.sum(X ** 2, axis=1) < 0.5 ** 2] = -1
    y[np.random.choice(n, int(noise_ratio * n))] *= -1
    return X, y


def q1(model, train_error, test_error, n_learners):
    filename = 'Q1.html'
    fig = make_subplots()
    fig.add_trace(go.Scatter(x=list(range(1, n_learners + 1)), y=train_error, mode='lines', name='Train Error'))
    fig.add_trace(go.Scatter(x=list(range(1, n_learners + 1)), y=test_error, mode='lines', name='Test Error'))

    fig.update_layout(
        title={
            'text': "Training and Test Errors vs Number of Classifiers",
            'x': 0.5, 'xanchor': 'center',
            'font': {'size': 20, 'color': 'black', 'family': 'Arial', 'weight': 'bold'} 
        },
        xaxis_title={
            'text': "Number of Classifiers",
            'font': {'size': 14, 'color': 'black', 'family': 'Arial', 'weight': 'bold'}  
        },
        yaxis_title={
            'text': "Misclassification Error",
            'font': {'size': 14, 'color': 'black', 'family': 'Arial', 'weight': 'bold'} 
        },
        legend=dict(x=0.98, y=0.98, xanchor='right', yanchor='top',
                     font={'size': 12, 'color': 'black', 'family': 'Arial', 'weight': 'bold'}),  
        margin=dict(l=20, r=20, t=30, b=20)
    )
    fig.show()


def q2(model, test_X, test_y,T,lims):
    func = lambda X: model.partial_predict(X, calssifiers)
    fig = make_subplots(rows=1, cols=4, subplot_titles=[f"<b>{t} Classifiers</b>" for t in T])
    for index, calssifiers in enumerate(T):
        fig.add_trace(decision_surface(func, lims[0], lims[1],density= 60, showscale=False),
                        row=1, col=index+1)
        
        fig.add_trace( go.Scatter(x=test_X[:, 0], y=test_X[:, 1], mode="markers", showlegend=False,
                       marker=dict(color=test_y, symbol=np.where(test_y == 1, "circle", "x"))),
                        row=1, col=index+1)


    fig.update_layout(height=500, width=1800, title={
            'text': "Decision Boundaries with Different Number of Classifiers",
            'x': 0.5, 'xanchor': 'center',
            'font': {'size': 20, 'color': 'black', 'family': 'Arial', 'weight': 'bold'} },
            margin=dict(t=80, b=20))
    fig.show()


def q3(model, test_error, test_X, test_y, lims):
    best_number_of_classifiers = np.argmin(test_error) + 1
    accuracy = 1 - round(test_error[best_number_of_classifiers - 1], 2) 
    func = lambda X: model.partial_predict(X, best_number_of_classifiers)
    fig = go.Figure([
        decision_surface(func, lims[0], lims[1], density=60, showscale= False),
        go.Scatter(x=test_X[:, 0], y=test_X[:, 1], mode="markers", showlegend=False,
            marker=dict(color=test_y, symbol=np.where(test_y == 1, "circle", "x")) )],
        layout=go.Layout(width=500, height=500, 
        title=f"Best Performing Ensemble: {best_number_of_classifiers} Classifiers, Accuracy: {accuracy}"
    ))
       
    fig.show()



def q4(model, train_X, train_y, lims):
    D = model.D_ / np.max(model.D_) * 5
    fig = go.Figure([
        decision_surface(model.predict, lims[0], lims[1], density=60, showscale=False),
        go.Scatter(x=train_X[:, 0], y=train_X[:, 1], mode="markers", showlegend=False,
                   marker=dict(size=D, color=train_y, symbol=np.where(train_y == 1, "circle", "x"),))],
        layout=go.Layout(width=800, height=500, title="Final AdaBoost Sample Distribution"))
    

    fig.show()


def fit_and_evaluate_adaboost(noise, n_learners=250, train_size=5000, test_size=500):
    (train_X, train_y), (test_X, test_y) = generate_data(train_size, noise), generate_data(test_size, noise)
    model = AdaBoost(DecisionStump, n_learners).fit(train_X,train_y)
    train_error = [model.partial_loss(train_X, train_y, t) for t in range(1,n_learners)]
    test_error = [model.partial_loss(test_X, test_y, t) for t in range(1,n_learners)]
    
    # Question 1: Train- and test errors of AdaBoost in noiseless case
    q1(model, train_error, test_error, n_learners)


    # Question 2: Plotting decision surfaces
    T = [5, 50, 100, 250]
    lims = np.array([np.r_[train_X, test_X].min(axis=0), np.r_[train_X, test_X].max(axis=0)]).T + np.array([-.1, .1])
    if noise == 0:
        q2(model, test_X, test_y,T,lims)

         # Question 3: Decision surface of best performing ensemble
        q3(model, test_error, test_X, test_y, lims)


    # # Question 4: Decision surface with weighted samples
    q4(model, train_X, train_y, lims)




if __name__ == '__main__':
    np.random.seed(0)
    for noise in [0,0.4]:
        fit_and_evaluate_adaboost(noise)
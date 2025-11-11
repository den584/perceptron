import numpy as np


# функции активации
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    return x * (1 - x)


#входы и правильные ответы
training_inputs = np.array([
    [1, 0, 1],
    [1, 1, 1],
    [1, 0, 0],
    [0, 1, 1]
])

training_outputs = np.array([[0, 1, 1, 0]]).T

#инициализация весов
np.random.seed(1)
# 3 входа → 23 нейрона
weights_input_hidden = 2 * np.random.random((3, 23)) - 1
# 23 нейрона → 1 выход
weights_hidden_output = 2 * np.random.random((23, 1)) - 1

#обучение
for epoch in range(1000):
    # прямой проход
    input_layer = training_inputs
    hidden_layer = sigmoid(np.dot(input_layer, weights_input_hidden))
    output_layer = sigmoid(np.dot(hidden_layer, weights_hidden_output))

 # ошибка
    output_error = training_outputs - output_layer

 # обратное распространение
    output_delta = output_error * sigmoid_derivative(output_layer)
    hidden_error = output_delta.dot(weights_hidden_output.T)
    hidden_delta = hidden_error * sigmoid_derivative(hidden_layer)

 # обновление весов
    weights_hidden_output += hidden_layer.T.dot(output_delta) * 0.7
    weights_input_hidden += input_layer.T.dot(hidden_delta) * 0.9

print("Результаты после обучения:")
print(output_layer)





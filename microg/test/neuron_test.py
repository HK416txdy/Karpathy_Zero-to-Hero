from microg.dot_vishualizer import draw_dot
from microg.Neuron import MLP

x = [2.0,3.0,-1.0]

n = MLP(3,[4,4,1])

print(n(x))
draw_dot(n(x))

xs = [
    [2.0,3.0,-1.0],
    [3.0,-1.0,0.5],
    [0.5,1.0,1.0],
    [1.0,1.0,-1.0],
]

ys = [1.0,-1.0,-1.0,1.0]  #目标输出
ypred = [n(x) for x in xs]

for k in range(20):
    #前向传播
    ypred = [n(x) for x in xs]

    #计算损失
    loss = sum((yout - ygt)**2 for ygt,yout in zip(ys,ypred))

    #清除梯度
    for p in n.parameters():
        p.grad = 0.0

    #反向传播
    loss.backward()

    #更新参数
    for p in n.parameters():
        p.data += -0.05 * p.grad

    print(k,loss.data)
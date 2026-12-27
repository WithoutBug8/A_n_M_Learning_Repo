import torch

# 1. Condition条件表达式
x = torch.tensor([1, 2, 3, 4, 5])
y = torch.tensor([10, 20, 30, 40, 50])
condition = x > 3
result = torch.where (condition, x, y)

print(result)   # Output: tensor ([10, 20, 30, 4, 5]) 在x中1，2，3不满足条件，那满足条件y的保留下来替代

# 2. arrange 生成等差数列，范围和步长
t = torch.arange(0, 10, 2)
print(t) # Output: tensor([0, 2, 4, 6, 8])

t2 = torch.arange(5, 0, -1)
print(t2) # Output: tensor([5, 4, 3, 2, 1])

# 3. 外积
v1 = torch.tensor([1, 2, 3])
v2 = torch.tensor([4, 5, 6])
result = torch.outer(v1, v2)
print(result)

# 4. cat拼接这个张量
t1 = torch.tensor([[[1, 2, 3], [4, 5, 6]], [[13, 14, 15], [16, 17, 18]]])
t2 = torch.tensor ([[[7, 8, 9], [10, 11, 12]], [[19, 20, 21], [22, 23, 24]]])
print(t1.shape)
result = torch.cat((t1, t2), dim=0) # 在第0维度拼接
print(result)
result2 = torch.cat((t1, t2), dim=-1) # 在最后一个维度进行拼接
print (result2)

# 5. unsqueeze在一个维度上新加一个维度
t1 = torch.tensor([1,2,3])
t2 = t1.unsqueeze(0)
print(t1.shape)
print(t2)
print(t2.shape)


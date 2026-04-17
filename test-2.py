import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(MultiHeadSelfAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size/heads

        self.values = nn.Linear(embed_size,embed_size,bias=False)
        self.keys = nn.Linear(embed_size,embed_size,bias=False)
        self.queries = nn.Linear(embed_size,embed_size,bias=False)
        self.fc_out = nn.Linear(embed_size,embed_size)

    def forward(self, x):
        batch_size, seq_length, _ =x.shape#10,20,256

        queries = self.queries(x)#10,20,256
        keys = self.keys(x)#10,20,256
        values = self.values(x)#10,20,256
        
        queries = queries.reshape(10,20,8,32)
        keys = keys.reshape(10,20,8,32)
        values = values.reshape(10,20,8,32) # 10,20,8,32

        attention = torch.matmul(queries,keys) 
        attention = attention / math.sqrt(self.head_dim)

        attention = F.softmax(attention,dim=-1)# 10,8,20,20
        out = torch.matmul(attention, values)# 10,8,32,32
        out = self.fc_out(out) # 10,20,256
        return out
     

# 示例用法
embed_size = 256  # 嵌入维度
heads = 8  # 注意力头数
attention = MultiHeadSelfAttention(embed_size, heads)

# 输入假数据 (batch_size, seq_length, embed_size)
x = torch.rand(10, 20, embed_size)
output = attention(x)
print(output.shape)  # 输出: (10, 20, 256)
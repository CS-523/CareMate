
import torch
import torch.nn as nn

import torch.nn.functional as F

def scaled_dot_product_attention(Q,K,V, mask=None):
	d_k = Q.size(-1)
	scores = torch.matmul(Q, K.transpose(-2, -1))/torch.sqrt(d_k)
	if mask is not None:
		scores = scores.masked_fill(mask==0, float('-inf'))
	attn_weights = F.softmax(scores, dim=-1)
	output = torch.matmul(attn_weights, V)
	return output, attn_weights

class MultiHeadAttention(nn.Module):
	def __init__(self, d_model, num_heads):
		super().__init__()
		assert d_model/num_heads == 0
		self.d_model = d_model
		self.num_heads = num_heads
		self.d_k = self.d_model//self.num_heads
		self.w_q = nn.Linear(d_model, d_model)
		self.w_k = nn.Linear(d_model, d_model)
		self.w_v = nn.Linear(d_model, d_model)
		self.w_o = nn.Linear(d_model, d_model)

	def split_heads(self, x):
		b = x.size(0)
		x = x.view(b, -1, self.num_heads, self.d_k)
		return x.transpose(1, 2) # (b, head, seq, d_k)
	
	def forward(self, Q,K,V, mask=None):
		Q = self.split_heads(self.w_q(Q))
		K = self.split_heads(self.w_k(K))
		V = self.split_heads(self.w_v(V))
		attn_out, attn_w = scaled_dot_product_attention(Q, K, V, None)
		b = attn_out.size(0)
		# # contiguous 保证内存连续
		attn_out = attn_out.transpose(1, 2).contiguous().view(b, -1, self.d_model)
		w_o = self.w_o(attn_out)
		return w_o, attn_w
	

class SinusoidalPositionalEncoding(nn.Module):
	def __init__(self, d_model, max_len=5000):
		super().__init__()
		pe = torch.zeros(max_len, d_model)
		position = torch.arange(0, max_len).unsqueeze(1)
		# # 1. 生成 [0, 2, 4, ..., 510]，共 256 个，对应每个维度对的索引 2i
		# → tensor([0., 2., 4., ..., 510.])
		# 2. 常数项：-log(10000) / 512 ≈ -0.01797
		# 3. 相乘：2i × (-log(10000)/512) = -log(10000^{2i/512})
		# 4. exp：exp(-log(10000^{2i/512})) = 1 / 10000^{2i/512}
		# div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0))/d_model))
		div_term = 1/10000.0**(torch.arange(0, d_model, 2).float()/d_model) ### 更加的直观
		pe[:, 0::2] = torch.sin(position * div_term) # 偶数维用sin，2是步长，0是起始点
		pe[:, 1::2] = torch.sin(position * div_term) # 奇数维用cos
		self.register_buffer('pe', pe.unsqueeze(0))

	def forward(self, x):
		return x + self.pe[:, : x.size(1)]

class PositionwiseFFN(nn.Module):
	def __init__(self, d_model, d_ff):
		super().__init__()
		self.fc1 = nn.Linear(d_model, d_ff)
		self.fc2 = nn.Linear(d_ff, d_model)

	def forward(self, x):
		return self.fc2(F.gelu(self.fc1(x)))


class TransformerEncoderLayer(nn.Module):
	def __init__(self, d_model, num_heads, d_ff):
		super().__init__()
		self.self_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
		self.ffn = PositionwiseFFN(d_model=d_model, d_ff=d_ff)
		self.norm1 = nn.LayerNorm(d_model)
		self.norm2 = nn.LayerNorm(d_model)
	def forward(self, x, mask=None):
		attn_out, _ = self.self_attn(self.norm1(x),self.norm1(x),self.norm1(x), mask)
		x = x + attn_out
		out = x + self.ffn(self.norm2(x))
		return out

class TransformersDecoderLayer(nn.Module):

	def __init__(self, d_model, num_heads, d_ff):
		super().__init__()
		self.self_attn = MultiHeadAttention(d_model, num_heads)
		self.cross_attn = MultiHeadAttention(d_model, num_heads)
		self.ffn = PositionwiseFFN(d_model, d_ff=d_ff)
		self.norm1 = nn.LayerNorm(d_model)
		self.norm2 = nn.LayerNorm(d_model)
		self.norm3 = nn.LayerNorm(d_model)

	def forward(self, x, enc_out, tgt_mask=None, mem_mask=None):
		a, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), tgt_mask)  # tgt_mask 指的是因果掩码
		x = x+a
		c, _ = self.cross_attn(self.norm2(x),self.norm2(enc_out),self.norm2(enc_out),mem_mask) # 交叉注意力的padding掩码
		
		x = x+c
		x = x + self.ffn(self.norm3(x))
		return x

		

class TransformerEncoder(nn.Module):
	def __init__(self, num_layers, d_model, num_heads, d_ff):
		super().__init__()
		self.layers = nn.ModuleList([TransformerEncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)])
		self.norm = nn.LayerNorm(d_model)
	

	def forward(self, x, mask):
		for layer in self.layers:
			x = layer(x, mask)
		return self.norm(x)


class TransformerDecoder(nn.Module):

	def __init__(self, num_layers, num_head, d_model, d_ff):
		super().__init__()
		self.layers = nn.ModuleList([TransformersDecoderLayer(d_model, num_head, d_ff) for _ in range(num_layers)])
		self.norm = nn.LayerNorm(d_model)

	def forward(self, x, enc_out, tgt_mask=None, mem_task=None):
		for layer in self.layers:
			x = layer(x, enc_out, tgt_mask, mem_task)
		
		return self.norm(x)

class Transformer(nn.Module):
	def __init__(self, num_heads, num_layers, d_model, d_ff, src_vocab_size, tgt_vocab_size):
		super().__init__()
		# 正弦位置编码是加到了embedding上了，所以V数据上是带有位置编码信息
		self.src_emded = nn.Embedding(src_vocab_size, d_model)
		self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model)
		self.pos_encoding = SinusoidalPositionalEncoding(d_model)
		self.encoder = TransformerEncoder(num_layers, d_model, num_heads, d_ff)
		self.decoder = TransformerDecoder(num_layers, num_heads, d_model, d_ff)
		self.lm_head = nn.Linear(d_model, tgt_vocab_size)

	def forward(self, src_ids, tgt_ids, src_mask=None, tgt_mask=None):
		src_x = self.pos_encoding(self.src_emded(src_ids))
		enc_out = self.encoder(src_x, src_mask)
		tgt_x = self.pos_encoding(self.tgt_embed(tgt_ids))
		dec_out = self.decoder(tgt_x, enc_out, tgt_mask, src_mask)
		logits = self.lm_head(dec_out)

		return logits
	


	





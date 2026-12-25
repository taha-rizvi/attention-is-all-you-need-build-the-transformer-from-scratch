"""
Attention Is All You Need: Build the Transformer From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_token_to_id_vocab
def build_token_to_id_vocab(sentences, specials=('<pad>', '<bos>', '<eos>', '<unk>')):
    # TODO: build a token-to-id dict with specials first, then corpus tokens in first-seen order.
    dic={}
    for i, spec in enumerate(specials):
        dic[spec]=i
    start=len(specials)
    for sentence in sentences:
        words = sentence.split(" ")
        for word in words:
            if word not in dic:
                dic[word]=start
                start+=1
    return dic
    pass

# Step 2 - build_id_to_token_vocab
def build_id_to_token_vocab(token_to_id):
    # TODO: build the inverse id-to-token dictionary from token_to_id
    id_to_token={}
    for k,i in token_to_id.items():
        id_to_token[i]=k
    return id_to_token
    pass

# Step 3 - encode_sentence_to_ids
def encode_sentence_to_ids(sentence, token_to_id, unk_token='<unk>'):
    # TODO: convert whitespace tokens of `sentence` to ids via `token_to_id`, using `unk_token`'s id for OOV
    
    sentence_arr=[]
    if sentence=='':
        return sentence_arr
    for token in sentence.split(" "):
        if token not in token_to_id:
            i=token_to_id[unk_token]
        else:
            i=token_to_id[token]
        sentence_arr.append(i)
    return sentence_arr
    pass

# Step 4 - decode_ids_to_tokens
def decode_ids_to_tokens(ids, id_to_token):
    # TODO: map each id in ids to its token string via id_to_token and return the list
    token_arr=[]
    for i in ids:
        token_arr.append(id_to_token[i])
    return token_arr
    pass

# Step 5 - pad_id_sequence
def pad_id_sequence(ids, max_len, pad_id):
    # TODO: return a list of length exactly max_len, padding with pad_id or truncating.
    if len(ids)==0:
        for i in range(max_len):
            ids.append(pad_id)
        return ids

    if(len(ids)==max_len):
        return ids
    elif len(ids)>max_len:
        return ids[:max_len]
    else:
        for i in range(max_len-len(ids)):
            ids.append(pad_id)
    return ids
    pass

# Step 6 - stack_padded_sequences_to_batch
import torch

def stack_padded_sequences_to_batch(padded_sequences):
    """Stack a list of equal-length padded id sequences into a 2D LongTensor batch."""
    # TODO: stack padded id sequences into a (B, L) torch.long tensor
    return torch.tensor(padded_sequences,dtype=torch.long)
    pass

# Step 7 - scale_embeddings_by_sqrt_d_model
import math
import torch

def scale_embeddings_by_sqrt_d_model(embeddings, d_model):
    """Scale a token embedding tensor by sqrt(d_model)."""
    return embeddings * math.sqrt(d_model)

# Step 8 - compute_positional_div_term
import math
import torch

def compute_positional_div_term(d_model):
    # Return a 1D FloatTensor of length d_model // 2 holding the sinusoidal frequency divisors
    even_indices = torch.arange(0, d_model, 2, dtype=torch.float32)
    return torch.exp(even_indices * (-math.log(10000.0) / d_model))

# Step 9 - build_position_index_column
import torch

def build_position_index_column(max_len):
    """Return a (max_len, 1) float tensor of [0, 1, ..., max_len-1]."""
    return torch.arange(max_len, dtype=torch.float32).unsqueeze(1)

# Step 10 - fill_even_indices_with_sin
import torch
def fill_even_indices_with_sin(pe, position, div_term):
    """Fill even feature indices of pe with sin(position * div_term)."""
    # TODO: write sin(position * div_term) into the even-indexed columns of pe and return it
    
        
    pe[...,0::2]=torch.sin(position*div_term).to(dtype=pe.dtype)
    return pe
    pass

# Step 11 - fill_odd_indices_with_cos
import torch

def fill_odd_indices_with_cos(pe, position, div_term):
    # TODO: fill the odd-indexed columns of pe with cos(position * div_term)
    pe[...,1::2]=torch.cos(position*div_term).to(dtype=pe.dtype)
    return pe
    pass

# Step 12 - build_sinusoidal_positional_encoding
import torch

def build_sinusoidal_positional_encoding(max_len, d_model):
    """Assemble the (max_len, d_model) sinusoidal positional encoding matrix."""
    # TODO: build the (max_len, d_model) sinusoidal positional encoding matrix
    pe=torch.zeros(max_len, d_model)
    div_term=compute_positional_div_term(d_model)
    position=build_position_index_column(max_len)
    pe=fill_even_indices_with_sin(pe,position,div_term)
    pe=fill_odd_indices_with_cos(pe,position,div_term)
    return pe
    pass

# Step 13 - add_positional_encoding_to_embeddings
import torch

def add_positional_encoding_to_embeddings(embedded_batch, positional_encoding):
    # TODO: add the first L rows of positional_encoding to embedded_batch and return the sum.
    B,L,d_model=embedded_batch.shape
    return embedded_batch+positional_encoding[:L][:]
  
    pass

# Step 14 - build_padding_mask
import torch

def build_padding_mask(token_ids, pad_id):
    """Return a (B, 1, 1, L) bool mask: True where token_ids != pad_id."""
    # TODO: build a boolean mask marking non-pad positions, shaped for broadcasting against attention scores
    B,L=token_ids.shape
    mask=token_ids!=pad_id
    return mask.reshape((B,1,1,L))
    pass

# Step 15 - build_causal_mask
import torch

def build_causal_mask(seq_len):
    """Return a (1, 1, seq_len, seq_len) bool mask, True on and below diagonal."""
    # TODO: build a lower-triangular boolean causal mask of shape (1, 1, seq_len, seq_len)
    x=torch.ones((1,1,seq_len,seq_len),dtype=torch.bool)
    mask=torch.tril(x)
    return mask
    pass

# Step 16 - combine_padding_and_causal_masks
import torch

def combine_padding_and_causal_masks(padding_mask, causal_mask):
    # TODO: combine a (B,1,1,L) padding mask with a (1,1,L,L) causal mask into (B,1,L,L).
    
    return torch.logical_and(padding_mask,causal_mask)
    pass

# Step 17 - compute_raw_attention_scores
import torch

def compute_raw_attention_scores(query, key):
    """Compute raw attention scores Q @ K^T over the last two dimensions."""
    # TODO: matmul query with the transpose of key over the last two axes
    return torch.matmul(query,torch.transpose(key,-1,-2))
    pass

# Step 18 - scale_attention_scores
import torch
import math

def scale_attention_scores(scores, d_k):
    # TODO: divide raw attention scores by sqrt(d_k) to stabilize softmax inputs
    return scores/math.sqrt(d_k)
    pass

# Step 19 - mask_attention_scores_with_neg_inf
import torch

def mask_attention_scores_with_neg_inf(scores, mask):
    """Set entries of scores where mask is False to -inf."""
    # TODO: replace blocked positions of scores with negative infinity
    masked_scores=scores.masked_fill(~mask,-torch.inf)
    return masked_scores
    pass

# Step 20 - softmax_attention_weights
import torch

def softmax_attention_weights(masked_scores):
    # TODO: softmax over the last axis, zeroing rows that are entirely -inf
    all_masked=torch.isneginf(masked_scores).all(dim=-1, keepdim=True)
    attn_weights=torch.softmax(masked_scores,dim=-1)
    return torch.where(all_masked,torch.zeros_like(attn_weights),attn_weights)
    pass

# Step 21 - apply_attention_weights_to_values
import torch

def apply_attention_weights_to_values(attention_weights, value):
    """Multiply attention weights by the value matrix to produce context vectors."""
    # TODO: combine attention weights (..., Lq, Lk) with value (..., Lk, d_v)
    return torch.matmul(attention_weights,value)
    pass

# Step 22 - scaled_dot_product_attention
import torch

def scaled_dot_product_attention(query, key, value, mask=None):
    """Run scaled dot-product attention; return (context, attention_weights)."""
    # TODO: chain raw scores, scale by sqrt(d_k), optionally mask, softmax, then mix values
    d_k=query.shape[-1]
    scores=compute_raw_attention_scores(query,key)
    scaled_scores=scale_attention_scores(scores, d_k)
    if mask==None:
        masked_scores=scaled_scores
    else:
        masked_scores=mask_attention_scores_with_neg_inf(scaled_scores,mask)
    attn_weights=softmax_attention_weights(masked_scores)

    return apply_attention_weights_to_values(attn_weights,value),attn_weights

    pass

# Step 23 - split_last_dim_into_heads
import torch

def split_last_dim_into_heads(tensor, num_heads):
    # TODO: reshape (B, L, d_model) into (B, L, num_heads, d_model // num_heads)
    B,L,d_model=tensor.shape
    return tensor.reshape((B,L,num_heads,d_model//num_heads))
    pass

# Step 24 - transpose_heads_before_sequence
import torch

def transpose_heads_before_sequence(split_tensor):
    # TODO: rearrange (B, L, num_heads, d_k) into (B, num_heads, L, d_k).
    return torch.transpose(split_tensor,1,2)
    pass

# Step 25 - merge_heads_back_to_model_dim
import torch

def merge_heads_back_to_model_dim(multi_head_tensor):
    # TODO: merge the head axis back into the feature axis to reconstruct d_model
    B,H,L,d_k=multi_head_tensor.shape
    transposed=torch.transpose(multi_head_tensor,1,2)
    return transposed.reshape((B,L,H*d_k))
    pass

# Step 26 - apply_linear_projection
def apply_linear_projection(x, weight, bias):
    # TODO: return x @ weight^T + bias (bias may be None) with shape (..., out_features)
    if bias==None:
        return x@weight.T
    return x@weight.T +bias
    pass

# Step 27 - project_to_query_key_value
def project_to_query_key_value(x, w_q, b_q, w_k, b_k, w_v, b_v):
    # TODO: project x into separate query, key, and value tensors via three linear layers
    q = apply_linear_projection(x,w_q,b_q)
    k = apply_linear_projection(x,w_k,b_k)
    v = apply_linear_projection(x,w_v,b_v)
    return q,k,v 
    pass

# Step 28 - split_qkv_into_heads
import torch

def split_qkv_into_heads(q, k, v, num_heads):
    # TODO: split each of q, k, v into (B, num_heads, L, d_k) and return as a tuple
    splt_q_h = split_last_dim_into_heads(q,num_heads)
    splt_k_h = split_last_dim_into_heads(k,num_heads)
    splt_v_h = split_last_dim_into_heads(v,num_heads)

    q_h = transpose_heads_before_sequence(splt_q_h)
    k_h = transpose_heads_before_sequence(splt_k_h)
    v_h = transpose_heads_before_sequence(splt_v_h)
    return q_h, k_h, v_h
    
    pass

# Step 29 - multi_head_scaled_dot_product_attention
import torch

def multi_head_scaled_dot_product_attention(q_h, k_h, v_h, mask=None):
    # TODO: run scaled dot-product attention over per-head Q, K, V and return (context, weights)
    return scaled_dot_product_attention(q_h, k_h, v_h, mask)
    pass

# Step 30 - merge_heads_and_project_output
import torch

def merge_heads_and_project_output(context, w_o, b_o):
    # TODO: merge the head axis back into d_model and apply the output linear projection.
    merged_context=merge_heads_back_to_model_dim(context)
    return apply_linear_projection(merged_context, w_o, b_o)
    pass

# Step 31 - assemble_multi_head_attention_forward
def assemble_multi_head_attention_forward(query, key, value, w_q, w_k, w_v, w_o, num_heads, mask=None):
    # TODO: project Q/K/V, split into heads, run scaled dot-product attention, merge heads, output projection.
    q = apply_linear_projection(query, w_q, None)
    k = apply_linear_projection(key, w_k, None)
    v = apply_linear_projection(value, w_v, None)
    q_h, k_h, v_h = split_qkv_into_heads(q, k ,v,num_heads)
    atten_scores,_=scaled_dot_product_attention(q_h,k_h,v_h,mask)
    return merge_heads_and_project_output(atten_scores,w_o,None)
    pass

# Step 32 - apply_ffn_first_linear_and_relu
def apply_ffn_first_linear_and_relu(x, w1, b1):
    # TODO: project x by w1, add b1, then apply a ReLU activation.
    return torch.clamp(torch.matmul(x,w1)+b1, 0.0)
    pass

# Step 33 - apply_ffn_second_linear
import torch

def apply_ffn_second_linear(hidden, w2, b2):
    # TODO: project hidden (..., d_ff) back to (..., d_model) via w2 and b2.
    return torch.matmul(hidden, w2)+b2
    pass

# Step 34 - position_wise_feed_forward_network
def position_wise_feed_forward_network(x, w1, b1, w2, b2):
    # TODO: compose the two FFN linears with a ReLU in between, returning shape (B, T, d_model).
    hidden=apply_ffn_first_linear_and_relu(x,w1,b1)
    return apply_ffn_second_linear(hidden,w2,b2)
    pass

# Step 35 - compute_layer_norm_mean_and_variance
import torch

def compute_layer_norm_mean_and_variance(x):
    # TODO: return (mean, variance) reduced over the last dim with shape (..., 1)
    variance, mean = torch.var_mean(x, dim=-1, correction=0, keepdim=True)
    return mean, variance
 
    pass

# Step 36 - normalize_and_scale_with_gamma_beta
import torch

def normalize_and_scale_with_gamma_beta(x, gamma, beta, eps=1e-5):
    # TODO: standardize x along the last axis then apply gamma and beta affine transform
    x_mean,x_var = compute_layer_norm_mean_and_variance(x)
    x_norm = (x-x_mean)/torch.sqrt(x_var+eps)
    y = gamma*x_norm + beta
    return y
    pass

# Step 37 - apply_residual_add_and_norm
import torch

def apply_residual_add_and_norm(residual_input, sublayer_output, gamma, beta, eps=1e-5):
    # TODO: combine the residual with the sublayer output and layer-normalize the result.
    return normalize_and_scale_with_gamma_beta(residual_input + sublayer_output, gamma, beta, eps)
    pass

# Step 38 - apply_dropout_with_keep_mask
def apply_dropout_with_keep_mask(x, keep_mask, keep_prob):
    # TODO: multiply x by the boolean keep_mask and rescale by 1/keep_prob.
    return (keep_mask.to(x.dtype)*x)/keep_prob

    pass

# Step 39 - encoder_layer_self_attention_sublayer
def encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head self-attention on x and wrap with residual add-and-norm.
    sublayer_output = assemble_multi_head_attention_forward(x, x, x, w_q, w_k, w_v, w_o, num_heads, src_mask)
    return apply_residual_add_and_norm(x, sublayer_output, gamma, beta)
    pass

# Step 40 - encoder_layer_feed_forward_sublayer
def encoder_layer_feed_forward_sublayer(x, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on x and wrap it with residual add-and-norm.
    sublayer_output = position_wise_feed_forward_network(x, w1, b1, w2, b2)
    return apply_residual_add_and_norm(x, sublayer_output, gamma, beta)
    pass

# Step 41 - assemble_encoder_layer
def assemble_encoder_layer(x, layer_params, num_heads, src_mask):
    # TODO: chain the self-attention sublayer and the feed-forward sublayer using layer_params.
    w_q, w_k, w_v, w_o ,attn_gamma, attn_beta, w1, b1, w2, b2, ffn_gamma, ffn_beta = layer_params['w_q'], layer_params['w_k'], layer_params['w_v'], layer_params['w_o'], layer_params['attn_gamma'], layer_params['attn_beta'], layer_params['w1'], layer_params['b1'], layer_params['w2'], layer_params['b2'], layer_params['ffn_gamma'], layer_params['ffn_beta']
    h = encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, attn_gamma, attn_beta, num_heads, src_mask)
    return encoder_layer_feed_forward_sublayer(h, w1, b1, w2, b2, ffn_gamma, ffn_beta)
    pass

# Step 42 - stack_encoder_layers
def stack_encoder_layers(x, encoder_layer_params_list, num_heads, src_mask):
    # TODO: sequentially apply each encoder layer to the running hidden state and return the final tensor.
    if len(encoder_layer_params_list) == 0:
        return x
    output_layer=x
    for layer_params in encoder_layer_params_list:
        output_layer = assemble_encoder_layer(output_layer, layer_params, num_heads, src_mask)
    return output_layer
    pass

# Step 43 - decoder_layer_masked_self_attention_sublayer
import torch

def decoder_layer_masked_self_attention_sublayer(y, w_q, w_k, w_v, w_o, gamma, beta, num_heads, tgt_mask):
    # TODO: run masked multi-head self-attention on y and wrap with residual add-and-norm.
    sublayer_output= assemble_multi_head_attention_forward(y, y, y, w_q, w_k, w_v, w_o, num_heads, tgt_mask)
    return apply_residual_add_and_norm(y, sublayer_output, gamma, beta)
    pass

# Step 44 - decoder_layer_cross_attention_sublayer
import torch

def decoder_layer_cross_attention_sublayer(y, encoder_output, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head cross-attention (Q from y, K/V from encoder_output) and wrap with add-and-norm
    if src_mask is not None:
        if len(src_mask.shape) <4 :
            batch, src_seq = src_mask.shape
            src_mask=src_mask.reshape((batch, 1, 1, src_seq))
    
    hidden_output=assemble_multi_head_attention_forward(y, encoder_output, encoder_output, w_q, w_k ,w_v, w_o, num_heads, src_mask)
    return apply_residual_add_and_norm(y, hidden_output, gamma, beta)
    pass

# Step 45 - decoder_layer_feed_forward_sublayer
import torch

def decoder_layer_feed_forward_sublayer(y, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on y and wrap it with residual add-and-norm
    sublayer_output = position_wise_feed_forward_network(y, w1, b1, w2, b2)
    return apply_residual_add_and_norm(y, sublayer_output, gamma, beta)
    pass

# Step 46 - assemble_decoder_layer
def assemble_decoder_layer(y, encoder_output, layer_params, num_heads, src_mask, tgt_mask):
    """Run a full decoder layer: masked self-attention, cross-attention, then FFN.

    layer_params keys (all torch tensors):
      masked self-attention : w_q_self, w_k_self, w_v_self, w_o_self, self_gamma, self_beta
      cross-attention       : w_q_cross, w_k_cross, w_v_cross, w_o_cross, cross_gamma, cross_beta
      feed-forward          : w1, b1, w2, b2, ffn_gamma, ffn_beta
    """
    # TODO: chain the three decoder sublayers using params from layer_params.
    w_q_self, w_k_self, w_v_self, w_o_self, self_gamma, self_beta = layer_params['w_q_self'], layer_params['w_k_self'], layer_params['w_v_self'], layer_params['w_o_self'], layer_params['self_gamma'], layer_params['self_beta']    
    w_q_cross, w_k_cross, w_v_cross, w_o_cross, cross_gamma, cross_beta = layer_params['w_q_cross'], layer_params['w_k_cross'], layer_params['w_v_cross'], layer_params['w_o_cross'], layer_params['cross_gamma'], layer_params['cross_beta']
    w1, b1, w2, b2, ffn_gamma, ffn_beta = layer_params['w1'], layer_params['b1'], layer_params['w2'], layer_params['b2'], layer_params['ffn_gamma'], layer_params['ffn_beta'] 
    self_output = decoder_layer_masked_self_attention_sublayer(y, w_q_self, w_k_self, w_v_self, w_o_self, self_gamma, self_beta, num_heads, tgt_mask)
    cross_output = decoder_layer_cross_attention_sublayer(self_output, encoder_output, w_q_cross, w_k_cross, w_v_cross, w_o_cross, cross_gamma, cross_beta, num_heads, src_mask)
    return decoder_layer_feed_forward_sublayer(cross_output, w1, b1, w2, b2, ffn_gamma, ffn_beta)
    pass

# Step 47 - stack_decoder_layers
def stack_decoder_layers(y, encoder_output, decoder_layer_params_list, num_heads, src_mask, tgt_mask):
    # TODO: sequentially apply each decoder layer to the running target hidden state.
    if len(decoder_layer_params_list)==0:
        return y
    layer_output=y
    for layer_params in decoder_layer_params_list:
        layer_output=assemble_decoder_layer(layer_output, encoder_output, layer_params, num_heads, src_mask ,tgt_mask)
    return layer_output
    pass

# Step 48 - apply_final_output_projection
def apply_final_output_projection(decoder_output, output_projection_weight, output_projection_bias=None):
    # TODO: project decoder hidden states (B, T, D) to vocabulary logits (B, T, V).
    return apply_linear_projection(decoder_output, output_projection_weight, output_projection_bias)
    pass

# Step 49 - tie_output_projection_to_token_embeddings
import torch

def tie_output_projection_to_token_embeddings(token_embedding_weight):
    """Return an output projection weight that shares storage with token_embedding_weight.

    Input shape: (vocab_size, d_model). Output shape: (d_model, vocab_size).
    """
    # TODO: return an output projection weight tied to the token embedding matrix
    return torch.transpose(token_embedding_weight,0,1)
    pass

# Step 50 - apply_log_softmax_over_vocab
def apply_log_softmax_over_vocab(logits):
    # TODO: Convert decoder logits (B, T, V) into log probabilities over the vocabulary axis.
    return torch.log_softmax(logits, dim = -1)
    pass

# Step 51 - run_transformer_forward
def run_transformer_forward(src_ids, tgt_ids, model_params, num_heads, pad_id):
    # model_params keys: src_embedding, tgt_embedding, encoder_layers, decoder_layers, output_projection
    # TODO: embed src with src_embedding and tgt with tgt_embedding, add PE, build masks,
    #       run encoder/decoder, project to log probs.
    src_embedding, tgt_embedding, encoder_layers, decoder_layers, output_projection = model_params['src_embedding'], model_params['tgt_embedding'], model_params['encoder_layers'], model_params['decoder_layers'], model_params['output_projection']
    vocab_size, d_model = src_embedding.shape
    src_len = src_ids.shape[1]
    tgt_len = tgt_ids.shape[1]
    max_len=max(src_len, tgt_len)
    scaled_src_embeddings = scale_embeddings_by_sqrt_d_model(src_embedding[src_ids], d_model)
    scaled_tgt_embeddings = scale_embeddings_by_sqrt_d_model(tgt_embedding[tgt_ids], d_model)
    pe = build_sinusoidal_positional_encoding(max_len, d_model)
    scaled_pe_src_embeddings = add_positional_encoding_to_embeddings(scaled_src_embeddings, pe)
    scaled_pe_tgt_embeddings = add_positional_encoding_to_embeddings(scaled_tgt_embeddings, pe)
    src_padding_mask = build_padding_mask(src_ids, pad_id)
    tgt_padding_mask = build_padding_mask(tgt_ids, pad_id)
    tgt_causal_mask = build_causal_mask(tgt_len)
    combined_tgt_mask = combine_padding_and_causal_masks(tgt_padding_mask, tgt_causal_mask)
    encoder_output = stack_encoder_layers(scaled_pe_src_embeddings, encoder_layers, num_heads, src_padding_mask)
    decoder_output = stack_decoder_layers(scaled_pe_tgt_embeddings, encoder_output, decoder_layers, num_heads, src_padding_mask, combined_tgt_mask)
    logits = apply_final_output_projection(decoder_output, output_projection)
    return apply_log_softmax_over_vocab(logits)
    pass

# Step 52 - init_encoder_layer_parameters
import torch
import math

def init_encoder_layer_parameters(d_model, num_heads, d_ff):
    """Return a dict of leaf tensors with requires_grad=True for one encoder layer."""
    assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

    # Xavier normal stds: sqrt(2.0 / (fan_in + fan_out))
    std_attn = math.sqrt(2.0 / (d_model + d_model))   # 1.0 / math.sqrt(d_model)
    std_ffn = math.sqrt(2.0 / (d_model + d_ff))

    # Scale BEFORE setting requires_grad=True so every tensor remains a leaf node
    w_q = (torch.randn((d_model, d_model), dtype=torch.float32) * std_attn).requires_grad_(True)
    w_k = (torch.randn((d_model, d_model), dtype=torch.float32) * std_attn).requires_grad_(True)
    w_v = (torch.randn((d_model, d_model), dtype=torch.float32) * std_attn).requires_grad_(True)
    w_o = (torch.randn((d_model, d_model), dtype=torch.float32) * std_attn).requires_grad_(True)

    w1 = (torch.randn((d_model, d_ff), dtype=torch.float32) * std_ffn).requires_grad_(True)
    w2 = (torch.randn((d_ff, d_model), dtype=torch.float32) * std_ffn).requires_grad_(True)

    b1 = torch.zeros((d_ff,), dtype=torch.float32, requires_grad=True)
    b2 = torch.zeros((d_model,), dtype=torch.float32, requires_grad=True)

    attn_gamma = torch.ones((d_model,), dtype=torch.float32, requires_grad=True)
    attn_beta = torch.zeros((d_model,), dtype=torch.float32, requires_grad=True)
    ffn_gamma = torch.ones((d_model,), dtype=torch.float32, requires_grad=True)
    ffn_beta = torch.zeros((d_model,), dtype=torch.float32, requires_grad=True)

    return {
        'w_q': w_q,
        'w_k': w_k,
        'w_v': w_v,
        'w_o': w_o,
        'w1': w1,
        'w2': w2,
        'b1': b1,
        'b2': b2,
        'attn_gamma': attn_gamma,
        'attn_beta': attn_beta,
        'ffn_gamma': ffn_gamma,
        'ffn_beta': ffn_beta,
    }

# Step 53 - init_decoder_layer_parameters
import torch
import math
def init_decoder_layer_parameters(d_model, num_heads, d_ff):
    # TODO: return a dict of requires_grad tensors for one decoder layer
    std_attn = math.sqrt(2.0/(d_model+d_model)) 
    std_ffn = math.sqrt(2.0/(d_model+d_ff))
    attn_shape = (d_model,d_model)
    ffn_shape =  (d_model, d_ff)
    w_q_self = (torch.randn(attn_shape, dtype=torch.float32)*std_attn).requires_grad_(True)
    w_k_self = (torch.randn(attn_shape, dtype=torch.float32)*std_attn).requires_grad_(True)
    w_v_self = (torch.randn(attn_shape, dtype=torch.float32)*std_attn).requires_grad_(True)
    w_o_self = (torch.randn(attn_shape, dtype=torch.float32)*std_attn).requires_grad_(True)
    w_q_cross = (torch.randn(attn_shape, dtype=torch.float32)*std_attn).requires_grad_(True)
    w_k_cross = (torch.randn(attn_shape, dtype=torch.float32)*std_attn).requires_grad_(True)
    w_v_cross = (torch.randn(attn_shape, dtype=torch.float32)*std_attn).requires_grad_(True)
    w_o_cross = (torch.randn(attn_shape, dtype=torch.float32)*std_attn).requires_grad_(True)
    w1 = (torch.randn(ffn_shape, dtype=torch.float32)*std_ffn).requires_grad_(True)
    w2 = (torch.randn((d_ff,d_model), dtype=torch.float32)*std_ffn).requires_grad_(True)
    b1 = torch.zeros((d_ff,), dtype=torch.float32, requires_grad=True)
    b2 = torch.zeros((d_model,), dtype=torch.float32, requires_grad=True)
    self_gamma = (torch.ones((d_model,), dtype=torch.float32)).requires_grad_(True)
    self_beta = (torch.zeros((d_model,), dtype=torch.float32)).requires_grad_(True)
    cross_gamma = (torch.ones((d_model,), dtype=torch.float32)).requires_grad_(True)
    cross_beta = (torch.zeros((d_model,), dtype=torch.float32)).requires_grad_(True)
    ffn_gamma = (torch.ones((d_model,), dtype=torch.float32)).requires_grad_(True)
    ffn_beta = (torch.zeros((d_model,), dtype=torch.float32)).requires_grad_(True)
    return {
        'w_q_self': w_q_self,
        'w_k_self': w_k_self,
        'w_v_self': w_v_self,
        'w_o_self': w_o_self,
        'w_q_cross': w_q_cross,
        'w_k_cross': w_k_cross,
        'w_v_cross': w_v_cross,
        'w_o_cross': w_o_cross,
        'w1': w1,
        'w2': w2,
        'b1': b1,
        'b2': b2,
        'self_gamma': self_gamma,
        'self_beta': self_beta,
        'cross_gamma': cross_gamma,
        'cross_beta': cross_beta,
        'ffn_gamma': ffn_gamma,
        'ffn_beta': ffn_beta
    }
    pass

# Step 54 - init_embedding_and_projection_parameters
import torch

def init_embedding_and_projection_parameters(vocab_size, d_model, tie_weights=True):
    """Allocate src/tgt embeddings and output projection (optionally tied)."""
    # TODO: allocate three (vocab_size, d_model) tensors with requires_grad=True
    src_embedding = torch.randn((vocab_size, d_model), requires_grad=True)
    tgt_embedding = torch.randn((vocab_size,d_model), requires_grad=True)
    if tie_weights:
        return {
            'src_embedding': src_embedding,
            'tgt_embedding': tgt_embedding,
            'output_projection': tgt_embedding
        }
    output_proj=torch.randn((vocab_size,d_model), requires_grad=True)
    return {
        'src_embedding': src_embedding,
        'tgt_embedding': tgt_embedding,
        'output_projection': output_proj
    }

    pass

# Step 55 - collect_model_parameters_into_list
import torch

def collect_model_parameters_into_list(encoder_layer_params, decoder_layer_params, embedding_params):
    seen = set()
    params = []

    def add_dict(d):
        for v in d.values():
            if isinstance(v, torch.Tensor) and v not in seen:
                seen.add(v)
                params.append(v)

    for layer_dict in encoder_layer_params:
        add_dict(layer_dict)

    for layer_dict in decoder_layer_params:
        add_dict(layer_dict)

    add_dict(embedding_params)

    return params

# Step 56 - shift_targets_right_with_start_token
def shift_targets_right_with_start_token(target_ids, start_token_id):
    # TODO: prepend start_token_id and drop the last column so output shape matches target_ids

    shifted_target_ids = target_ids.new_full(target_ids.shape, start_token_id)
    if target_ids.size(1) > 1:
        shifted_target_ids[:,1:]=target_ids[:,:-1]
    return shifted_target_ids
    pass

# Step 57 - compute_noam_learning_rate
def compute_noam_learning_rate(step, d_model, warmup_steps):
    # TODO: return the Noam warmup learning rate for the given step.
    return d_model**(-1/2)*min(step**(-1/2), step*warmup_steps**(-3/2))


    pass

# Step 58 - build_uniform_smoothing_distribution
import torch

def build_uniform_smoothing_distribution(shape, vocab_size, epsilon):
    # TODO: return a float tensor of `shape` filled with epsilon / (vocab_size - 2).
    q = torch.zeros(shape)
    return torch.fill(q,epsilon/(vocab_size-2))
    pass

# Step 59 - set_confidence_on_gold_tokens
import torch

def set_confidence_on_gold_tokens(smoothed_distribution, gold_token_ids, confidence):
    """Place confidence mass at gold-token positions of a smoothed target distribution."""
    # TODO: write the confidence value at each gold token id along the vocab axis
    index_tensor= gold_token_ids.unsqueeze(-1).long()
    
    return torch.scatter(smoothed_distribution, -1, index_tensor, confidence)
    pass

# Step 60 - zero_pad_column_and_pad_token_rows
import torch

def zero_pad_column_and_pad_token_rows(smoothed_distribution, gold_token_ids, pad_id):
    # TODO: zero the pad column and the rows where the gold token equals pad_id
    out = smoothed_distribution.clone()
    out[...,pad_id]=0.0
    mask = gold_token_ids.long()==pad_id
    out[mask]=0.0
    return out
    pass

# Step 61 - compute_label_smoothed_kl_loss
import torch

def compute_label_smoothed_kl_loss(log_probabilities, smoothed_distribution):
    """Return the summed KL loss over all (batch, time, vocab) entries."""
    out = -(smoothed_distribution * log_probabilities).sum()
    return out + 0.0
    pass

# Step 62 - average_loss_over_non_pad_tokens
import torch

def average_loss_over_non_pad_tokens(total_loss, gold_token_ids, pad_id):
    # TODO: divide total_loss by the count of non-pad tokens in gold_token_ids
    non_pad_ids= gold_token_ids!=pad_id
    return total_loss/non_pad_ids.sum().clamp(min=1)
    pass

# Step 63 - compute_token_accuracy_ignoring_pad
import torch

def compute_token_accuracy_ignoring_pad(log_probabilities, gold_token_ids, pad_id):
    # TODO: argmax over vocab, compare to gold, average over non-pad positions only
    predicted_ids =log_probabilities.argmax(dim=-1)
    non_pad_mask = gold_token_ids!=pad_id
    correct_ids = (predicted_ids==gold_token_ids) & non_pad_mask
    return correct_ids.sum()/non_pad_mask.sum().clamp(min=1)
    pass

# Step 64 - initialize_adam_optimizer_state
import torch

def initialize_adam_optimizer_state(parameter_list):
    """Allocate Adam m, v zero buffers and a step counter t=0."""
    # TODO: allocate zero buffers for first and second moments, plus step counter
    
    m_list = []
    v_list = []
    
    t=0
    for parameters in parameter_list:
       parameter_tensor = torch.tensor(parameters)
       m_list.append(torch.zeros_like(parameter_tensor))
       v_list.append(torch.zeros_like(parameter_tensor))
    return {
        'm':m_list,
        'v':v_list,
        't':t
    }
    pass

# Step 65 - update_adam_first_moment
import torch

def update_adam_first_moment(m_prev, grad, beta1):
    """Return m_t = beta1 * m_prev + (1 - beta1) * grad."""
    # TODO: apply the Adam first-moment EMA update and return the new tensor
    m_t= beta1*m_prev + (1-beta1)*grad
    return m_t
    pass

# Step 66 - update_adam_second_moment
import torch

def update_adam_second_moment(v_prev, grad, beta2):
    """Return v_t = beta2 * v_prev + (1 - beta2) * grad ** 2."""
    # TODO: apply Adam's EMA update for the second moment of the gradient
    v_t = beta2 * v_prev + (1-beta2) * grad**2
    return v_t
    pass

# Step 67 - apply_adam_bias_correction
import torch

def apply_adam_bias_correction(m_t, v_t, beta1, beta2, step):
    """Return bias-corrected (m_hat, v_hat) for Adam at the given step."""
    # TODO: divide each moment by (1 - beta**step) using its respective beta
    m_hat = m_t/(1-beta1**step) 
    v_hat = v_t/(1-beta2**step)
    return (m_hat, v_hat)
    pass

# Step 68 - compute_adam_parameter_update
import torch

def compute_adam_parameter_update(m_hat, v_hat, learning_rate, epsilon):
    """Return delta = learning_rate * m_hat / (sqrt(v_hat) + epsilon); the caller subtracts it."""
    # TODO: compute the Adam step from the bias-corrected moments without tracking gradients
    with torch.no_grad():
        return learning_rate*m_hat/(torch.sqrt(v_hat)+epsilon)
    pass

# Step 69 - apply_adam_step_to_all_parameters
import torch

def apply_adam_step_to_all_parameters(parameter_list, optimizer_state, learning_rate, beta1=0.9, beta2=0.98, epsilon=1e-9):
    # TODO: increment t, then for each param with a grad update m, v, bias-correct, and subtract delta in place.
    m_prev_list = optimizer_state['m']
    v_prev_list = optimizer_state['v']
    t = optimizer_state['t']
    t+=1 
    new_m_list=[]
    new_v_list=[]
    for i, param in enumerate(parameter_list):
        m_t=torch.zeros_like(m_prev_list[i])
        v_t=torch.zeros_like(v_prev_list[i])
        if param.grad is not None:
            
        
            m_t = update_adam_first_moment(m_prev_list[i], param.grad, beta1)
            v_t = update_adam_second_moment(v_prev_list[i], param.grad, beta2)   
            m_hat ,v_hat = apply_adam_bias_correction(m_t, v_t, beta1, beta2, t)
            delt = compute_adam_parameter_update(m_hat, v_hat, learning_rate, epsilon)
            
            param.data -= delt
        new_m_list.append(m_t)
        new_v_list.append(v_t)
    optimizer_state['m']=new_m_list
    optimizer_state['v']=new_v_list
    optimizer_state['t']=t
    return optimizer_state

    pass

# Step 70 - zero_all_parameter_gradients
import torch

def zero_all_parameter_gradients(parameter_list):
    """Clear the .grad of every parameter tensor before the next backward pass."""
    # TODO: clear the accumulated gradient on every parameter tensor in the list
    for param in parameter_list:
        param.grad = None
    pass

# Step 71 - compute_batch_training_loss
def compute_batch_training_loss(src_batch, tgt_batch, model_params, config):
    """One teacher-forced forward pass -> label-smoothed KL loss averaged over non-pad tokens.

    model_params (read only; the same dict run_transformer_forward takes):
      src_embedding, tgt_embedding, output_projection, encoder_layers, decoder_layers
    config keys:
      pad_id, start_id, vocab_size, smoothing, num_heads
    """
    # TODO: shift targets right, run the forward pass, build smoothed targets, and average the KL loss over non-pad tokens.
    pad_id, start_id, vocab_size, smoothing, num_heads = config['pad_id'], config['start_id'], config['vocab_size'], config['smoothing'], config['num_heads']
    shifted_tgt_batch = shift_targets_right_with_start_token(tgt_batch, start_id)
    log_probs = run_transformer_forward(src_batch, shifted_tgt_batch, model_params, num_heads, pad_id)
    smoothed_distribution = build_uniform_smoothing_distribution(log_probs.shape, vocab_size, smoothing)
    smoothed_distribution = set_confidence_on_gold_tokens(smoothed_distribution, tgt_batch, 1-smoothing)
    smoothed_distribution = zero_pad_column_and_pad_token_rows(smoothed_distribution, tgt_batch, pad_id)
    loss = compute_label_smoothed_kl_loss(log_probs, smoothed_distribution)
    return average_loss_over_non_pad_tokens(loss, tgt_batch, pad_id)
    pass

# Step 72 - run_training_step_with_backprop
import torch

def run_training_step_with_backprop(src_batch, tgt_batch, parameter_list, model_params, optimizer_state, step_number, config):
    """Run one training iteration: zero grads, forward, backward, Noam LR, Adam step.

    Returns the scalar loss value for the step as a Python float.
    """
    # TODO: zero grads, compute loss, backward, look up Noam LR, apply Adam step
    warmup_steps, d_model =  config['warmup_steps'], config['d_model']
    lr = compute_noam_learning_rate(step_number, d_model, warmup_steps)
    if 'beta1' and 'beta2' and 'epsilon' in config.keys():

        beta1, beta2, epsilon = config['beta1'], config['beta2'], config['epsilon']
        optimizer_state = apply_adam_step_to_all_parameters(parameter_list, optimizer_state, lr, beta1, beta2 ,epsilon)
    else:
    
        optimizer_state = apply_adam_step_to_all_parameters(parameter_list, optimizer_state, lr)
    zero_all_parameter_gradients(parameter_list)
    loss = compute_batch_training_loss(src_batch, tgt_batch, model_params, config)
    loss.backward()
    return loss.item()
    pass

# Step 73 - run_training_loop_for_steps
def run_training_loop_for_steps(batches, parameter_list, model_params, optimizer_state, num_steps, config):
    """Run num_steps training iterations, cycling through batches, and return per-step losses."""
    # TODO: iterate for num_steps steps, calling run_training_step_with_backprop each time
    losses = []
    for step in range(1,num_steps+1):
        src_batch, tgt_batch = batches[(step-1)%len(batches)]
        loss = run_training_step_with_backprop(src_batch, tgt_batch,  parameter_list, model_params, optimizer_state, step, config)
        losses.append(loss)
    return losses
    pass

# Step 74 - pick_next_token_by_argmax
import torch

def pick_next_token_by_argmax(final_step_logits):
    """Greedy: return argmax token id per batch row.

    final_step_logits: FloatTensor of shape (batch, vocab_size)
    returns: LongTensor of shape (batch,)
    """
    # TODO: pick the next greedy token id by taking the argmax over the vocab axis
    highest_scoring_ids = final_step_logits.argmax(dim=-1)
    return highest_scoring_ids
    pass

# Step 75 - compute_length_penalty
def compute_length_penalty(sequence_length, alpha):
    # TODO: return the Google NMT length penalty for the given sequence_length and alpha.
    return ((5+sequence_length)/6)**alpha
    
    pass

# Step 76 - compute_candidate_scores
import torch

def compute_candidate_scores(beam_scores, next_token_log_probs):
    # TODO: add each beam's running log-prob to its row of next-token log probs.
    return beam_scores.unsqueeze(-1)+next_token_log_probs
    pass

# Step 77 - select_top_k_candidates
import torch

def select_top_k_candidates(candidate_scores, k):
    # TODO: pick the top k (beam_index, token_id, score) triples from candidate_scores
    num_beams, vocab_size = candidate_scores.shape
    scores,i =  torch.topk(candidate_scores.flatten(), k,  largest=True, sorted=True)
    beam_indices = i //vocab_size
    token_ids = i % vocab_size
    return {
        'beam_indices': beam_indices,
        'token_ids': token_ids,
        'scores': scores
    }
    pass

# Step 78 - append_tokens_to_beam_sequences
import torch

def append_tokens_to_beam_sequences(beam_sequences, beam_indices, token_ids):
    # TODO: gather parent beam rows and append the new token ids as the last column
    parent_rows = beam_sequences[beam_indices]
    next_tokens = token_ids.unsqueeze(-1)
    return torch.concat([parent_rows,next_tokens],dim = -1)
    pass

# Step 79 - mark_finished_beams
import torch

def mark_finished_beams(token_ids, finished_flags, end_token_id):
    # TODO: return updated boolean finished flags for each beam given the new token ids
    return finished_flags | (token_ids==end_token_id)
    pass

# Step 80 - select_best_finished_beam
def select_best_finished_beam(finished_sequences, finished_scores, alpha):
    # TODO: return the finished beam with the highest length-penalized score
    max_score=-torch.inf
    best_sequence=None
    for sequence,score in zip(finished_sequences, finished_scores):
        penalty = compute_length_penalty(len(sequence), alpha)
        if (score/penalty) >max_score:
            max_score=score/penalty
            best_sequence=sequence

    return {
        'sequence': best_sequence,
        'score': max_score
    }
    pass


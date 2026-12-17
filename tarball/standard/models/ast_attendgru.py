from keras.models import Model
from keras.layers import Input, Maximum, Dense, Embedding, Reshape, GRU, merge, LSTM, Dropout, BatchNormalization, Activation, concatenate, multiply, MaxPooling1D, Conv1D, Flatten, Bidirectional, CuDNNGRU, RepeatVector, Permute, TimeDistributed, dot
from keras.backend import tile, repeat, repeat_elements
from keras.optimizers import RMSprop, Adamax
import keras
import keras.utils
import tensorflow as tf

class AstAttentionGRUModel:
    def __init__(self, config):
        self.srcvocabsize = config['datvocabsize']
        self.comvocabsize = config['comvocabsize']
        self.astvocabsize = config['smlvocabsize']
        self.srclen = config['datlen']
        self.comlen = config['comlen']
        self.astlen = config['smllen']

        
        self.embdims = 100
        self.ast_embdims = 10
        self.recurrent_units = 256
        self.num_input = 3
    def create_model(self):
        
        # Model inputs
        src_input = Input(shape=(self.srclen,))
        com_input = Input(shape=(self.comlen,))
        ast_input = Input(shape=(self.astlen,))
        
        # Embedding layers for our two encoder - src code input and ast input
        src_embedding = Embedding(output_dim=self.embdims, input_dim=self.srcvocabsize, mask_zero=False)(src_input)
        ast_embedding = Embedding(output_dim=self.ast_embdims, input_dim=self.astvocabsize, mask_zero=False)(ast_input)

        # Encoder1 - AST
        # Returns sequences at each time step and state after final step
        ast_encoder = CuDNNGRU(self.recurrent_units, return_state=True, return_sequences=True)
        ast_encoder_out, ast_state = ast_encoder(ast_embedding)

        # Encoder2 - source code
        # Returns sequences at each time step and state after final step
        src_encoder = CuDNNGRU(self.recurrent_units, return_state=True, return_sequences=True)
        src_encoder_out, src_state = src_encoder(src_embedding, initial_state=ast_state)
        

        # Decoder
        decoder_embedding = Embedding(output_dim=self.embdims, input_dim=self.comvocabsize, mask_zero=False)(com_input)
        decoder = CuDNNGRU(self.recurrent_units, return_sequences=True)
        decoder_out = decoder(decoder_embedding, initial_state=src_state)

        # AST Attention
        ast_attn = dot([decoder_out, ast_encoder_out], axes=[2, 2])
        ast_attn = Activation('softmax')(ast_attn)
        ast_context = dot([ast_attn, ast_encoder_out], axes=[2, 1])

        # SRC Attention
        src_attn = dot([decoder_out, src_encoder_out], axes=[2, 2])
        src_attn = Activation('softmax')(src_attn)
        src_context = dot([src_attn, src_encoder_out], axes=[2, 1])
        
        # combined context
        context = concatenate([src_context, decoder_out, ast_context])

        # Dense classifier
        out = TimeDistributed(Dense(self.recurrent_units, activation="relu"))(context)
        out = Flatten()(out)
        out = Dense(self.comvocabsize, activation="softmax")(out)
        model = Model(inputs=[src_input, com_input, ast_input], outputs=out)
        
        model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        return self.num_input, model

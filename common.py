import tensorflow as tf

class BatchNormalization(tf.keras.layers.BatchNormalization):
    """
    Custom BatchNormalization that respects frozen state during inference.
    If layer.trainable = False, it uses stored moving statistics and skips gamma/beta updates.
    """
    def call(self, inputs, training=False):
        training = tf.logical_and(training, self.trainable)
        return super().call(inputs, training)

def convolutional(input_layer, filters_shape, downsample=False, activate=True, bn=True, activate_type='leaky'):
    assert len(filters_shape) == 4, "filters_shape must be (kernel_h, kernel_w, in_channels, out_channels)"

    if downsample:
        input_layer = tf.keras.layers.ZeroPadding2D(((1, 0), (1, 0)))(input_layer)
        padding = 'valid'
        strides = 2
    else:
        padding = 'same'
        strides = 1

    conv = tf.keras.layers.Conv2D(
        filters=filters_shape[-1],
        kernel_size=filters_shape[0:2],
        strides=strides,
        padding=padding,
        use_bias=not bn,
        kernel_regularizer=tf.keras.regularizers.l2(0.0005),
        kernel_initializer=tf.random_normal_initializer(stddev=0.01),
        bias_initializer=tf.constant_initializer(0.)
    )(input_layer)

    if bn:
        conv = BatchNormalization()(conv)

    if activate:
        if activate_type == "leaky":
            conv = tf.nn.leaky_relu(conv, alpha=0.1)
        elif activate_type == "mish":
            conv = mish(conv)

    return conv

def softplus(x, threshold=20.):
    return tf.where(
        x > threshold, x,
        tf.where(x < -threshold, tf.exp(x), tf.math.log(1 + tf.exp(x)))
    )

def mish(x):
    return x * tf.tanh(tf.math.log(1 + tf.exp(x)))

def residual_block(input_layer, input_channel, filter_num1, filter_num2, activate_type='leaky'):
    """
    Residual block with two convolutional layers and a skip connection.
    """
    shortcut = input_layer
    conv = convolutional(input_layer, filters_shape=(1, 1, input_channel, filter_num1), activate_type=activate_type)
    conv = convolutional(conv, filters_shape=(3, 3, filter_num1, filter_num2), activate_type=activate_type)
    return shortcut + conv

def upsample(input_layer):
    """
    Nearest-neighbor upsampling that doubles spatial dimensions.
    """
    input_shape = tf.shape(input_layer)
    return tf.image.resize(input_layer, size=(input_shape[1] * 2, input_shape[2] * 2), method='nearest')
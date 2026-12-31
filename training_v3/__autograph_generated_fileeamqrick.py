# coding=utf-8
from __future__ import annotations
def outer_factory():

    def inner_factory(ag__):

        def tf__load_image(filepath: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            with ag__.FunctionScope('load_image', 'fscope', ag__.STD) as fscope:
                do_return = False
                retval_ = ag__.UndefinedReturnValue()
                raw = ag__.converted_call(ag__.ld(tf).io.read_file, (ag__.ld(filepath),), None, fscope)
                image = ag__.converted_call(ag__.ld(tf).image.decode_image, (ag__.ld(raw),), dict(channels=3, expand_animations=False), fscope)
                image = ag__.converted_call(ag__.ld(tf).image.resize, (ag__.ld(image), ag__.ld(IMAGE_SIZE)), None, fscope)
                ag__.converted_call(ag__.ld(image).set_shape, ((*ag__.ld(IMAGE_SIZE), 3),), None, fscope)
                label_onehot = ag__.converted_call(ag__.ld(tf).one_hot, (ag__.ld(label), ag__.ld(NUM_CLASSES)), None, fscope)
                try:
                    do_return = True
                    retval_ = (ag__.ld(image), ag__.ld(label_onehot))
                except:
                    do_return = False
                    raise
                return fscope.ret(retval_, do_return)
        return tf__load_image
    return inner_factory
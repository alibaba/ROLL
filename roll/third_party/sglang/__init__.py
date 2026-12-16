import sglang as sgl

patch = None
if sgl.__version__ == '0.4.10.post2':
    from roll.third_party.sglang import v0410post2_patch
    patch = v0410post2_patch
elif sgl.__version__ == '0.5.2':
    from roll.third_party.sglang import v052_patch
    patch = v052_patch
elif sgl.__version__ in ['0.5.4.post2', '0.5.5.post3', '0.5.6.post2', '0.5.7']:
    from roll.third_party.sglang import v054_patch
    patch = v054_patch
elif sgl.__version__ == "1.0.0":
    from roll.third_party.sglang import v100_patch as patch
else:
     raise NotImplementedError(f"Scale aligner version sglang:{sgl.__version__} is not supported.")

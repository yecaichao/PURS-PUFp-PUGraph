PU-MPNN reference files

The supported command only prepares graph tensors. See ../README.md.
The train.py script constructs a model with the training call commented out.
The release_check_train.py script is a separate short TensorFlow check, outside
the supported graph command. Both scalers fit only training rows.
Compatibility with the input format used by purs.graph.pu_mpnn.prepare
has not been validated for production use.

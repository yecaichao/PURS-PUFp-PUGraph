Historical PU-MPNN reference files

The supported command only prepares graph tensors. See ../README.md.
The archived train.py constructs a model but its training call is commented out.
The release_check_train.py script is a separate short TensorFlow check, outside
the supported graph command. Both legacy scalers now fit only training rows.
Their input conventions and compatibility with the current representation
have not been validated for production use.

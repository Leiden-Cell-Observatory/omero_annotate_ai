# OMERO helpers

## Connections

::: omero_annotate_ai.omero.simple_connection.SimpleOMEROConnection
    options:
      members: [connect, load_config_files, create_connection_from_config, connect_saved, known_servers, forget_server]

::: omero_annotate_ai.omero.simple_connection.KnownServer

### Saved logins (tokens)

::: omero_annotate_ai.omero.tokens
    options:
      members: [SavedLogin, saved_logins, login_for, save_login, forget_login]

## Tracking tables and configs

::: omero_annotate_ai.omero.omero_functions.list_annotation_tables

::: omero_annotate_ai.omero.omero_functions.read_tracking_table

::: omero_annotate_ai.omero.omero_functions.read_table_rows

::: omero_annotate_ai.omero.omero_functions.find_annotation_config_for_table

## Trained models

::: omero_annotate_ai.omero.model_files
    options:
      members: [attach, list_models, fetch, save_model, local_models]

## Deleting a training set

::: omero_annotate_ai.omero.omero_functions.delete_training_set

def export_hf_checkpoint(model, export_dir):
    model.save_pretrained(export_dir)

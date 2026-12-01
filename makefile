VENV_DIR=.venv

.PHONY: install activate reset

$(VENV_DIR):
	python3 -m venv $(VENV_DIR)

install: $(VENV_DIR)
	$(VENV_DIR)/bin/pip install --upgrade pip
	$(VENV_DIR)/bin/pip install -r requirements.txt

activate:
	@echo "Run: source $(VENV_DIR)/bin/activate"

reset:
	rm -rf $(VENV_DIR)
	$(MAKE) install

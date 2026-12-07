"""Validate the explicitly selected model before admitting a research campaign.

Unconfigured legacy launches retain their original destination restriction.
This policy concerns API routing only, never scientific acceptance criteria.
"""
import re

API_DESTINATIONS = {
    'tsinghua': 'https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1',
    'openai': 'https://api.openai.com/v1',
    'openai-relay': 'http://127.0.0.1:18765/v1',
}

def validate_model_selection(config, provider):
    selection = config.get('model_selection')
    if selection is None:
        if provider.base_url != API_DESTINATIONS['tsinghua']:
            raise ValueError('Campaign provider differs from the explicitly authorized destination')
        return
    if (not isinstance(selection, dict)
            or set(selection) != {'api_profile', 'base_url', 'model'}
            or not isinstance(selection.get('api_profile'), str)
            or selection['api_profile'] not in API_DESTINATIONS
            or selection.get('base_url') != API_DESTINATIONS[selection['api_profile']]
            or not isinstance(selection.get('model'), str)
            or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_./:+-]{0,199}', selection['model'])):
        raise ValueError('Invalid explicit campaign model selection')
    if (provider.base_url, provider.model) != (selection['base_url'], selection['model']):
        raise ValueError('Campaign provider does not match the pinned API and model selection')

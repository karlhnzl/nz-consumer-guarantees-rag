import unittest
from unittest.mock import patch
from io import StringIO
from colorama import Fore, Style
from cli import colour_text, read_question

class ColourTests(unittest.TestCase):
    def test_colour_and_reset_for_terminal(self):
        self.assertEqual(colour_text('You: ', Fore.LIGHTCYAN_EX, True), Fore.LIGHTCYAN_EX + 'You: ' + Style.RESET_ALL)
        self.assertEqual(colour_text('Assistant: hello', Fore.LIGHTYELLOW_EX, True), Fore.LIGHTYELLOW_EX + 'Assistant: hello' + Style.RESET_ALL)

    def test_redirected_output_is_plain(self):
        self.assertEqual(colour_text('Assistant: hello', Fore.LIGHTYELLOW_EX, False), 'Assistant: hello')

    def test_input_colour_remains_active_until_input_returns(self):
        output = StringIO()
        def simulate_input(prompt):
            self.assertEqual(output.getvalue(), Fore.LIGHTCYAN_EX)
            self.assertEqual(prompt, '\nYou: ')
            return '  hello  '
        with patch('sys.stdout', output), patch('builtins.input', side_effect=simulate_input):
            self.assertEqual(read_question(True), 'hello')
        self.assertEqual(output.getvalue(), Fore.LIGHTCYAN_EX + Style.RESET_ALL)

    def test_input_colour_resets_on_interrupt(self):
        output = StringIO()
        with patch('sys.stdout', output), patch('builtins.input', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                read_question(True)
        self.assertEqual(output.getvalue(), Fore.LIGHTCYAN_EX + Style.RESET_ALL)

if __name__ == '__main__':
    unittest.main()

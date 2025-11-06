from django.core.management.base import BaseCommand
from calls.tasks import process_scheduled_callbacks, cleanup_old_callbacks


class Command(BaseCommand):
    help = 'Process scheduled callbacks manually'

    def add_arguments(self, parser):
        parser.add_argument(
            '--cleanup',
            action='store_true',
            help='Also run cleanup of old callbacks',
        )

    def handle(self, *args, **options):
        self.stdout.write('Processing scheduled callbacks...')
        
        # Process scheduled callbacks
        result = process_scheduled_callbacks.delay()
        self.stdout.write(f'Callback processing task queued: {result.id}')
        
        if options['cleanup']:
            self.stdout.write('Running cleanup of old callbacks...')
            cleanup_result = cleanup_old_callbacks.delay()
            self.stdout.write(f'Cleanup task queued: {cleanup_result.id}')
        
        self.stdout.write(
            self.style.SUCCESS('Successfully queued callback processing tasks')
        )


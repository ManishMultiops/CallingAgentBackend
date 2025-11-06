from django.core.management.base import BaseCommand
from django.utils import timezone
from data_management.models import Lead
from calls.models import Call
from calls.tasks import initiate_call_task


class Command(BaseCommand):
    help = 'Initiate calls for leads scheduled at or before now and not yet processed'

    def handle(self, *args, **options):
        now = timezone.now()
        print(f"[CRON] process_scheduled_leads started at {now} (server tz)")
        due_leads = Lead.objects.filter(
            scheduled_call_at__isnull=False,
            scheduled_call_at__lte=now,
            scheduled_call_processed=False
        )[:100]

        processed = 0
        for lead in due_leads:
            try:
                msg = f"[CRON] Initiating scheduled call for lead {lead.id} - {lead.name} at {lead.scheduled_call_at} (now={now})"
                self.stdout.write(self.style.NOTICE(msg))
                print(msg)
                call = Call.objects.create(
                    lead=lead,
                    user=lead.user,
                    status='initiated',
                    property_context=lead.property.__dict__ if lead.property else None
                )
                result = initiate_call_task(call.id)
                if "Call initiated" in result:
                    lead.scheduled_call_processed = True
                    lead.status = 'in_progress'
                    lead.save()
                    processed += 1
                    print(f"[CRON] Call started for lead {lead.id} (result={result})")
                else:
                    warn = f"[CRON] Failed to initiate call for lead {lead.id}: {result}"
                    self.stdout.write(self.style.WARNING(warn))
                    print(warn)
            except Exception as e:
                err = f"[CRON] Error initiating scheduled call for lead {lead.id}: {e}"
                self.stdout.write(self.style.ERROR(err))
                print(err)
                continue

        done = f"[CRON] Finished. Processed {processed} scheduled lead calls"
        self.stdout.write(self.style.SUCCESS(done))
        print(done)



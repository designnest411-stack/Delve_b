-- Serialize upload reservations and deletion with research admission.
begin;
create or replace function public.reserve_document(p_id uuid, p_owner uuid, p_name text, p_bytes int, p_limit int)
returns boolean language plpgsql set search_path=public as $$
begin
  perform pg_advisory_xact_lock(hashtextextended(p_owner::text, 0));
  if (select count(*) from research_documents where owner_id=p_owner
      and status in ('processing','ready')) >= p_limit then return false; end if;
  insert into research_documents(id,owner_id,filename,size_bytes,storage_path)
    values (p_id,p_owner,p_name,p_bytes,p_owner::text||'/uploads/'||p_id::text||'.pdf');
  return true;
end;
$$;

create or replace function public.detach_document(p_id uuid, p_owner uuid)
returns text language plpgsql set search_path=public as $$
begin
  perform pg_advisory_xact_lock(hashtextextended(p_owner::text, 0));
  if not exists (select 1 from research_documents where id=p_id and owner_id=p_owner and status<>'processing')
    then return 'missing'; end if;
  if exists (select 1 from research_sessions where owner_id=p_owner and status in ('queued','running')
             and uploaded_paper_ids ? p_id::text) then return 'busy'; end if;
  update research_sessions set uploaded_paper_ids=uploaded_paper_ids-p_id::text, checkpoint=null
    where owner_id=p_owner and uploaded_paper_ids ? p_id::text;
  update research_documents set status='deleted',updated_at=now() where id=p_id and owner_id=p_owner;
  delete from document_chunks where document_id=p_id and owner_id=p_owner;
  return 'deleted';
end;
$$;
revoke all on function public.reserve_document(uuid,uuid,text,int,int),
  public.detach_document(uuid,uuid) from public, anon, authenticated;
grant execute on function public.reserve_document(uuid,uuid,text,int,int),
  public.detach_document(uuid,uuid) to service_role;
commit;
